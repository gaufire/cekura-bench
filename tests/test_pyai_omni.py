"""Unit and mock-WebSocket integration tests for ``PyAIOmniAdapter``.

Exercises the complete Omni v2 wire protocol against an in-process mock server:
subprotocol auth, binary 0x01/0x02/0x03 framing, type-vs-event key asymmetry,
rate=16000/24000 negotiation, idle_check_in="off", playback_ack receipts on
playout drain and barge-in cuts, client-loop mock tool calls, caller_transcript
turn replacement, credential redaction, and full Cekura Runner + audit_run.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
import websockets

from mock_tools.server import MockToolServer
from service import events as ev
from service.adapters.base import AdapterError, SessionConfig, ToolSpec, TurnDetection
from service.adapters.pyai_omni import (
    DEFAULT_MODEL,
    DEFAULT_VOICE,
    REDACTED,
    TAG_AUDIO,
    TAG_CONTROL,
    TAG_TRANSCRIPT,
    PyAIOmniAdapter,
)
from service.audit import audit_run
from service.audio import write_wav
from service.clips import ClipSpec, Corpus, Voice
from service.probes import CallerTranscription, ResponseLatency
from service.registry import PROVIDERS
from service.runner import RunSpec, Runner


def _pack_audio(pcm: bytes) -> bytes:
    return bytes([TAG_AUDIO]) + pcm


def _pack_transcript(text: str) -> bytes:
    return bytes([TAG_TRANSCRIPT]) + text.encode("utf-8")


def _pack_control(payload: dict[str, Any]) -> bytes:
    return bytes([TAG_CONTROL]) + json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _sine_pcm(rate: int, duration_s: float, amplitude: int = 8000) -> bytes:
    """Audible PCM16 tone so Cekura's onset detector sees clear speech energy."""
    n = int(rate * duration_s)
    return b"".join(struct.pack("<h", int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / rate))) for i in range(n))


def _make_adapter(log: ev.EventLog | None = None, **kwargs: Any) -> PyAIOmniAdapter:
    return PyAIOmniAdapter(
        api_key=kwargs.pop("api_key", "test-api-key-12345"),
        log=log or ev.EventLog(ev.Clock()),
        config=SessionConfig(**kwargs.pop("config_kwargs", {})),
        **kwargs,
    )


class MockOmniServer:
    """Local mock Omni v2 WebSocket server enforcing binary framing and subprotocol auth."""

    def __init__(
        self,
        *,
        expected_key: str = "test-api-key-12345",
        mode: str = "echo_reply",
        audio_out_rate: int = 24000,
        reject_configure: dict[str, Any] | None = None,
        playback_ack_supported: bool = True,
        reply_audio_s: float = 0.2,
        wait_for_silence: bool = False,
    ) -> None:
        self.expected_key = expected_key
        self.mode = mode
        self.audio_out_rate = audio_out_rate
        self.reject_configure = reject_configure
        self.playback_ack_supported = playback_ack_supported
        self.reply_audio_s = reply_audio_s
        self.wait_for_silence = wait_for_silence

        self.request_paths: list[str] = []
        self.subprotocols_seen: list[list[str]] = []
        self.received_controls: list[dict[str, Any]] = []
        self.received_audio_bytes: int = 0
        self.received_audio_chunks: int = 0
        self.non_binary_frames: int = 0
        self.untagged_or_bad_controls: list[dict[str, Any]] = []
        self._server: websockets.Server | None = None
        self.url: str = ""

    def _select_subprotocol(
        self, _connection: Any, subprotocols: list[websockets.Subprotocol]
    ) -> websockets.Subprotocol | None:
        raw = [str(s) for s in subprotocols]
        self.subprotocols_seen.append(raw)
        if "pyai.v1" in raw and f"pyai-key.{self.expected_key}" in raw:
            return websockets.Subprotocol("pyai.v1")
        return None

    async def __aenter__(self) -> "MockOmniServer":
        self._server = await websockets.serve(
            self._handler,
            "127.0.0.1",
            0,
            select_subprotocol=self._select_subprotocol,
            max_size=None,
        )
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/v1/omni"
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handler(self, ws: websockets.ServerConnection) -> None:
        path = ws.request.path if ws.request else ""
        self.request_paths.append(path)
        parsed = urllib.parse.urlsplit(path)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        in_rate = int(query.get("rate", "24000"))

        # Check subprotocol auth
        if ws.subprotocol != "pyai.v1":
            await ws.close(code=4401, reason="invalid_api_key")
            return

        await ws.send(
            _pack_control(
                {
                    "event": "hello",
                    "protocol": "v2",
                    "session_id": "omni_sess_mock_001",
                    "audio_in": f"pcm16@{in_rate}",
                    "audio_out": f"pcm16@{self.audio_out_rate}",
                }
            )
        )
        await ws.send(
            _pack_control(
                {
                    "event": "session_started",
                    "session_id": "omni_sess_mock_001",
                    "audio_in": f"pcm16@{in_rate}",
                    "audio_out": f"pcm16@{self.audio_out_rate}",
                }
            )
        )

        configured = False
        replied = False
        tool_called = False
        barge_in_flushed = False
        speech_bytes = 0
        trailing_silence_bytes = 0
        reply_sent_at_audio_bytes = 0

        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray)):
                    self.non_binary_frames += 1
                    continue
                frame = bytes(raw)
                if not frame:
                    continue
                tag, body = frame[0], frame[1:]

                if tag == TAG_CONTROL:
                    msg = json.loads(body.decode("utf-8"))
                    self.received_controls.append(msg)
                    if "type" not in msg or "event" in msg:
                        self.untagged_or_bad_controls.append(msg)
                        continue

                    kind = msg["type"]
                    if kind == "configure":
                        if self.reject_configure is not None:
                            await ws.send(_pack_control(self.reject_configure))
                            continue
                        configured = True
                        ack = {
                            "event": "configured",
                            "voice_id": msg.get("voice_id") or DEFAULT_VOICE,
                            "language_active": msg.get("language") or "en",
                            "language_fallback": False,
                            "audio_out": f"pcm16@{self.audio_out_rate}",
                            "endpointing_ms": msg.get("endpointing_ms", 500),
                            "idle_check_in": msg.get("idle_check_in", "auto"),
                            "idle_check_in_enabled": msg.get("idle_check_in", "auto") != "off",
                            "idle_check_in_thresholds_s": [] if msg.get("idle_check_in") == "off" else [8, 20, 40],
                            "playback_ack": bool(msg.get("playback_ack")) and self.playback_ack_supported,
                            "tools": len(msg.get("tools") or []),
                        }
                        await ws.send(_pack_control(ack))
                    elif kind == "tool_result":
                        reply_id = "2" * 32
                        pcm = _sine_pcm(self.audio_out_rate, 0.12)
                        await ws.send(_pack_control({"event": "turn", "role": "assistant"}))
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "audio_segment_start",
                                    "reply_id": reply_id,
                                    "segment_id": "1",
                                    "turn": 2,
                                    "sample_rate": self.audio_out_rate,
                                }
                            )
                        )
                        await ws.send(_pack_audio(pcm))
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "audio_segment_done",
                                    "reply_id": reply_id,
                                    "segment_id": "1",
                                    "turn": 2,
                                    "sent_samples": len(pcm) // 2,
                                }
                            )
                        )
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "transcript",
                                    "role": "assistant",
                                    "text": "I found your record, James Carter. What date works for your visit?",
                                    "final": True,
                                }
                            )
                        )
                        await ws.send(
                            _pack_control({"event": "reply_generation_done", "reply_id": reply_id, "turn": 2})
                        )
                    elif kind == "playback_progress":
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "reply_playback_done",
                                    "reply_id": msg["reply_id"],
                                    "turn": 1,
                                }
                            )
                        )
                    elif kind == "session_ending":
                        await ws.send(_pack_control({"event": "session_end"}))
                        await ws.close(code=1000, reason="client_ending")
                        return

                elif tag == TAG_AUDIO:
                    self.received_audio_bytes += len(body)
                    self.received_audio_chunks += 1
                    if not configured:
                        continue
                    has_energy = any(b != 0 for b in body)
                    if has_energy:
                        speech_bytes += len(body)
                        trailing_silence_bytes = 0
                    elif speech_bytes > 0:
                        trailing_silence_bytes += len(body)

                    # Emulate realistic server-side endpointing: reply once speech is followed
                    # by brief trailing silence (or in unit tests that send speech-only bursts
                    # when wait_for_silence=False).
                    endpointed = speech_bytes >= in_rate // 10 and (
                        not self.wait_for_silence or trailing_silence_bytes >= in_rate // 10
                    )
                    if self.mode == "echo_reply" and not replied and endpointed:
                        replied = True
                        reply_id = "1" * 32
                        pcm = _sine_pcm(self.audio_out_rate, self.reply_audio_s)
                        await ws.send(_pack_transcript("Hi, I'd like "))
                        await ws.send(_pack_transcript("to book."))
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "caller_transcript",
                                    "role": "user",
                                    "text": "Hi, I'd like to book an appointment with Doctor Lee, please.",
                                    "final": True,
                                    "turn": 1,
                                }
                            )
                        )
                        await ws.send(_pack_control({"event": "turn", "role": "assistant"}))
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "audio_segment_start",
                                    "reply_id": reply_id,
                                    "segment_id": "1",
                                    "turn": 1,
                                    "sample_rate": self.audio_out_rate,
                                }
                            )
                        )
                        # Send in 2 chunks to exercise multi-chunk timeline accounting
                        mid = (len(pcm) // 4) * 2
                        await ws.send(_pack_audio(pcm[:mid]))
                        await ws.send(_pack_audio(pcm[mid:]))
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "audio_segment_done",
                                    "reply_id": reply_id,
                                    "segment_id": "1",
                                    "turn": 1,
                                    "sent_samples": len(pcm) // 2,
                                }
                            )
                        )
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "transcript",
                                    "role": "assistant",
                                    "text": "Sure, I can help you book with Doctor Lee.",
                                    "final": True,
                                }
                            )
                        )
                        await ws.send(
                            _pack_control({"event": "reply_generation_done", "reply_id": reply_id, "turn": 1})
                        )

                    elif self.mode == "tool_call" and not tool_called and speech_bytes >= in_rate // 10:
                        tool_called = True
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "caller_transcript",
                                    "role": "user",
                                    "text": "This is James Carter, my number is 202-555-0188.",
                                    "final": True,
                                    "turn": 1,
                                }
                            )
                        )
                        await ws.send(
                            _pack_control(
                                {
                                    "event": "tool_call",
                                    "call_id": "call_lookup_01",
                                    "name": "lookup_patient",
                                    "arguments": json.dumps({"phone": "2025550188"}),
                                }
                            )
                        )

                    elif self.mode == "barge_in":
                        if not replied and speech_bytes >= in_rate // 10:
                            replied = True
                            reply_sent_at_audio_bytes = self.received_audio_bytes
                            reply_id = "a" * 32
                            # Send a long 2.5s reply fast (faster than realtime), just like production S2S
                            pcm = _sine_pcm(self.audio_out_rate, 2.5)
                            await ws.send(_pack_control({"event": "turn", "role": "assistant"}))
                            await ws.send(
                                _pack_control(
                                    {
                                        "event": "audio_segment_start",
                                        "reply_id": reply_id,
                                        "segment_id": "1",
                                        "turn": 1,
                                        "sample_rate": self.audio_out_rate,
                                    }
                                )
                            )
                            await ws.send(_pack_audio(pcm))
                            await ws.send(
                                _pack_control(
                                    {
                                        "event": "audio_segment_done",
                                        "reply_id": reply_id,
                                        "segment_id": "1",
                                        "turn": 1,
                                        "sent_samples": len(pcm) // 2,
                                    }
                                )
                            )
                        elif (
                            replied
                            and not barge_in_flushed
                            and has_energy
                            and (self.received_audio_bytes - reply_sent_at_audio_bytes) > in_rate // 2
                        ):
                            barge_in_flushed = True
                            await ws.send(_pack_control({"event": "flush", "reason": "barge_in"}))
                            await ws.send(
                                _pack_control({"event": "reply_interrupted", "reply_id": "a" * 32, "turn": 1})
                            )
        except websockets.ConnectionClosed:
            return


# ── Configuration, registry, and exclusions ─────────────────────────────────


class TestPyAIOmniConfig:
    def test_registered_in_service_registry(self):
        entry = PROVIDERS["pyai-omni"]
        assert entry.adapter is PyAIOmniAdapter
        assert entry.default_model == DEFAULT_MODEL
        assert entry.credential_env == "PYAI_API_KEY"
        assert entry.default_voice == DEFAULT_VOICE
        assert len(entry.discloses) >= 2

    def test_unsupported_configurations_declared_up_front(self):
        assert PyAIOmniAdapter.unsupported_reason(SessionConfig(turn_detection=TurnDetection("manual")))
        assert PyAIOmniAdapter.unsupported_reason(SessionConfig(modality="text"))
        assert PyAIOmniAdapter.unsupported_reason(SessionConfig(turn_detection=TurnDetection("semantic_vad")))
        assert PyAIOmniAdapter.unsupported_reason(
            SessionConfig(turn_detection=TurnDetection("server_vad", threshold=0.5))
        )
        assert PyAIOmniAdapter.unsupported_reason(
            SessionConfig(turn_detection=TurnDetection("server_vad", prefix_padding_ms=300))
        )
        assert PyAIOmniAdapter.unsupported_reason(
            SessionConfig(turn_detection=TurnDetection("server_vad", silence_duration_ms=25))
        )
        assert PyAIOmniAdapter.unsupported_reason(
            SessionConfig(turn_detection=TurnDetection("server_vad", silence_duration_ms=6000))
        )

        # Supported server_vad configs
        assert PyAIOmniAdapter.unsupported_reason(SessionConfig()) is None
        assert (
            PyAIOmniAdapter.unsupported_reason(
                SessionConfig(turn_detection=TurnDetection("server_vad", silence_duration_ms=200))
            )
            is None
        )
        assert (
            PyAIOmniAdapter.unsupported_reason(
                SessionConfig(turn_detection=TurnDetection("server_vad", silence_duration_ms=500))
            )
            is None
        )

    def test_configure_payload_uses_type_key_idle_off_playback_ack_and_client_tools(self):
        read_tool = ToolSpec(
            name="lookup_patient", description="Find patient", parameters={"type": "object", "properties": {}}
        )
        write_tool = ToolSpec(
            name="book_appointment", description="Book slot", parameters={"type": "object", "properties": {}}
        )
        a = _make_adapter(
            config_kwargs={
                "instructions": "Be brief.",
                "first_message": "Thanks for calling Cedarwood.",
                "voice": "stock_dorit_en_us",
                "tools": (read_tool, write_tool),
                "turn_detection": TurnDetection("server_vad", silence_duration_ms=500),
            }
        )
        payload = a._configure_payload()
        assert payload["type"] == "configure"
        assert "event" not in payload
        assert payload["language"] == "en"
        assert payload["idle_check_in"] == "off"
        assert payload["playback_ack"] is True
        assert payload["voice_id"] == "stock_dorit_en_us"
        assert payload["endpointing_ms"] == 500
        assert "greeting" not in payload
        assert "Thanks for calling Cedarwood." in payload["persona"]
        assert payload["tools"] == [
            {
                "name": "lookup_patient",
                "description": "Find patient",
                "parameters": {"type": "object", "properties": {}},
                "execution": "client",
                "side_effect": "read",
            },
            {
                "name": "book_appointment",
                "description": "Book slot",
                "parameters": {"type": "object", "properties": {}},
                "execution": "client",
                "side_effect": "action",
            },
        ]

    def test_supports_16khz_and_24khz_input_rates_and_rejects_other_rates(self):
        a16 = _make_adapter(input_rate=16000)
        assert a16.input_rate == 16000
        assert a16.caller_timeline.rate == 16000
        assert a16.output_rate == 24000
        assert "rate=16000" in a16._connect_url()
        assert "format=pcm16" in a16._connect_url()

        a24 = _make_adapter(input_rate=24000)
        assert a24.input_rate == 24000
        assert "rate=24000" in a24._connect_url()

        with pytest.raises(AdapterError, match="input_rate"):
            _make_adapter(input_rate=44100)

    def test_connect_url_never_carries_api_key_even_if_present_in_env_url(self):
        a = _make_adapter(url="wss://api.pyai.com/v1/omni?api_key=leaked&foo=bar")
        url = a._connect_url()
        assert "api_key" not in url
        assert "leaked" not in url
        assert "format=pcm16" in url
        assert "rate=24000" in url


# ── Event handling, transcripts, and sanitization ───────────────────────────


class TestPyAIOmniEvents:
    def test_caller_transcript_replaces_superseded_turn_in_place(self):
        a = _make_adapter()
        a._handle_transcript_delta("Tomorrow")
        a._handle({"event": "caller_transcript", "role": "user", "text": "Tomorrow.", "final": True, "turn": 1})
        assert a.caller_text == ["Tomorrow."]
        a._handle(
            {
                "event": "caller_transcript",
                "role": "user",
                "text": "Tomorrow afternoon around three.",
                "final": True,
                "turn": 2,
                "replaces_turn": 1,
            }
        )
        assert a.caller_text == ["Tomorrow afternoon around three."]
        assert len(list(a.log.of_kind(ev.CALLER_TRANSCRIPT))) == 2

    def test_0x02_delta_fallback_flushes_when_no_caller_transcript_receipt_arrives(self):
        a = _make_adapter()
        a._handle_transcript_delta("Hello ")
        a._handle_transcript_delta("there.")
        assert a.caller_text == []
        a._handle({"event": "turn", "role": "assistant"})
        assert a.caller_text == ["Hello there."]
        assert a.log.last(ev.CALLER_TRANSCRIPT).data["source"] == "0x02_delta"

    def test_sanitizes_api_key_and_sensitive_fields_in_raw_logs_and_errors(self, tmp_path: Path):
        secret = "test-supersecret-key-999"
        log = ev.EventLog(ev.Clock(), path=tmp_path / "events.jsonl", raw_path=tmp_path / "raw.jsonl")
        a = _make_adapter(api_key=secret, log=log)
        a._handle(
            {
                "event": "error",
                "code": "bad_auth",
                "message": f"rejected pyai-key.{secret} and raw {secret}",
                "kb_token": "kb_secret_abc",
                "authorization": "Bearer xyz",
            }
        )
        log.close()
        raw_text = (tmp_path / "raw.jsonl").read_text()
        events_text = (tmp_path / "events.jsonl").read_text()
        assert secret not in raw_text
        assert secret not in events_text
        assert "kb_secret_abc" not in raw_text
        assert "Bearer xyz" not in raw_text
        assert REDACTED in raw_text

    def test_transcripts_pending_is_false_for_in_band_streaming(self):
        a = _make_adapter()
        assert a.transcripts_pending is False

    async def test_outbound_control_frame_rejects_event_key_without_type(self):
        class DummySocket:
            async def send(self, _data: bytes) -> None:
                pass

        a = _make_adapter()
        a._ws = DummySocket()
        with pytest.raises(AdapterError, match="keyed on 'type'"):
            await a._send_json({"event": "configure"})

    def test_redacts_resume_token_and_captures_call_id_as_session_id(self, tmp_path: Path):
        log = ev.EventLog(ev.Clock(), path=tmp_path / "events.jsonl", raw_path=tmp_path / "raw.jsonl")
        a = _make_adapter(log=log)
        a._handle({"event": "hello", "protocol": 2, "call_id": "call_live_abc123", "audio_out": "pcm16@24000"})
        a._handle(
            {
                "event": "session_started",
                "call_id": "call_live_abc123",
                "resume_token": "EPHEMERAL_RESUME_SECRET_XYZ",
                "resume_ttl_ms": 30000,
            }
        )
        log.close()
        assert a.session_id == "call_live_abc123"
        raw_text = (tmp_path / "raw.jsonl").read_text()
        assert "EPHEMERAL_RESUME_SECRET_XYZ" not in raw_text
        assert f'"resume_token": "{REDACTED}"' in raw_text

    def test_multi_segment_reply_generation_done_before_final_segment_done_emits_single_audio_span(self):
        """Production Omni can emit reply_generation_done while segment 2 PCM is still arriving."""
        a = _make_adapter()
        rid = "b" * 32
        a._handle({"event": "audio_segment_start", "reply_id": rid, "segment_id": "1", "turn": 1, "sample_rate": 24000})
        a._handle_audio(_sine_pcm(24000, 0.05))
        a._handle({"event": "audio_segment_done", "reply_id": rid, "segment_id": "1", "turn": 1, "sent_samples": 1200})
        a._handle({"event": "audio_segment_start", "reply_id": rid, "segment_id": "2", "turn": 1, "sample_rate": 24000})
        a._handle({"event": "transcript", "role": "assistant", "text": "Sure, what day works?", "final": True})
        a._handle_audio(_sine_pcm(24000, 0.05))
        # reply_generation_done arrives mid-segment-2
        a._handle({"event": "reply_generation_done", "reply_id": rid, "turn": 1})
        assert a.agent_text == ["Sure, what day works?"]
        assert list(a.log.of_kind(ev.AGENT_AUDIO_END)) == []
        assert list(a.log.of_kind(ev.RESPONSE_DONE)) == []
        # Remaining PCM of segment 2 arrives without emitting a duplicate AGENT_AUDIO_START
        a._handle_audio(_sine_pcm(24000, 0.05))
        a._handle({"event": "audio_segment_done", "reply_id": rid, "segment_id": "2", "turn": 1, "sent_samples": 2400})
        assert len(list(a.log.of_kind(ev.AGENT_AUDIO_START))) == 1
        assert len(list(a.log.of_kind(ev.AGENT_AUDIO_END))) == 1
        assert len(list(a.log.of_kind(ev.RESPONSE_DONE))) == 1
        assert a.log.last(ev.AGENT_AUDIO_END).data["sample"] == 3600


# ── Local mock Omni WS server integration tests ─────────────────────────────


class TestPyAIOmniMockServer:
    async def test_connect_send_audio_receive_reply_and_playback_ack_on_drain(self, tmp_path: Path):
        secret = "test-mock-key-abc"
        async with MockOmniServer(expected_key=secret, mode="echo_reply", reply_audio_s=0.1) as server:
            log = ev.EventLog(ev.Clock(), path=tmp_path / "events.jsonl", raw_path=tmp_path / "raw.jsonl")
            a = PyAIOmniAdapter(
                api_key=secret,
                log=log,
                url=server.url,
                config=SessionConfig(
                    instructions="Be helpful.",
                    voice="stock_dorit_en_us",
                    turn_detection=TurnDetection("server_vad", silence_duration_ms=500),
                ),
            )
            async with a:
                assert a.session_id == "omni_sess_mock_001"
                assert a.session_ack["playback_ack"] is True
                assert a.session_ack["idle_check_in"] == "off"
                assert a.session_ack["endpointing_ms"] == 500
                assert a.state()["session"]["playback_ack_active"] is True

                # Verify subprotocol auth and clean URL
                assert server.subprotocols_seen == [["pyai.v1", f"pyai-key.{secret}"]]
                assert "api_key" not in server.request_paths[0]
                assert "format=pcm16" in server.request_paths[0]
                assert "rate=24000" in server.request_paths[0]

                # Stream caller audio (0x01 binary frames)
                chunk = _sine_pcm(24000, 0.02)
                for _ in range(10):
                    await a.send_audio(chunk)
                    await asyncio.sleep(0.01)

                # Wait for reply + playout drain + playback_progress ack
                deadline = asyncio.get_running_loop().time() + 3.0
                while asyncio.get_running_loop().time() < deadline:
                    if any(m.get("type") == "playback_progress" for m in server.received_controls):
                        break
                    await asyncio.sleep(0.02)

            log.close()

            assert server.non_binary_frames == 0
            assert server.untagged_or_bad_controls == []
            assert server.received_audio_chunks == 10
            assert a.agent_timeline.n_samples == int(24000 * 0.1)
            assert a.caller_text == ["Hi, I'd like to book an appointment with Doctor Lee, please."]
            assert a.agent_text == ["Sure, I can help you book with Doctor Lee."]
            assert a.transcripts_pending is False

            # Verify playback_progress was sent with exact sample count
            acks = [m for m in server.received_controls if m.get("type") == "playback_progress"]
            assert len(acks) == 1
            assert acks[0]["reply_id"] == "1" * 32
            assert acks[0]["segment_id"] == "1"
            assert acks[0]["played_samples"] == int(24000 * 0.1)

            # Verify session_ending sent on close
            assert any(m.get("type") == "session_ending" for m in server.received_controls)

            # Verify normalized events and sanitized raw logs
            assert a.log.first(ev.SESSION_OPEN) is not None
            assert a.log.first(ev.SESSION_CONFIGURED) is not None
            assert a.log.first(ev.AGENT_AUDIO_START) is not None
            assert a.log.first(ev.AGENT_AUDIO_END) is not None
            assert a.log.first(ev.RESPONSE_DONE).data["status"] == "completed"
            assert a.log.last(ev.SESSION_CLOSED).data["by"] == "harness"
            assert secret not in (tmp_path / "raw.jsonl").read_text()
            assert secret not in (tmp_path / "events.jsonl").read_text()

    async def test_16khz_input_rate_connects_and_streams_cleanly(self):
        async with MockOmniServer(mode="echo_reply", audio_out_rate=24000, reply_audio_s=0.05) as server:
            a = PyAIOmniAdapter(
                api_key="test-api-key-12345",
                log=ev.EventLog(ev.Clock()),
                url=server.url,
                input_rate=16000,
                config=SessionConfig(turn_detection=TurnDetection("server_vad", silence_duration_ms=200)),
            )
            async with a:
                assert "rate=16000" in server.request_paths[0]
                assert a.session_ack["endpointing_ms"] == 200
                await a.send_audio(_sine_pcm(16000, 0.1))
                await asyncio.sleep(0.2)
            assert a.caller_timeline.rate == 16000
            assert a.agent_timeline.rate == 24000

    async def test_connect_refuses_bad_auth_without_leaking_key(self):
        secret = "test-wrong-secret-xyz"
        async with MockOmniServer(expected_key="test-real-key") as server:
            a = PyAIOmniAdapter(api_key=secret, log=ev.EventLog(ev.Clock()), url=server.url)
            with pytest.raises(AdapterError) as exc_info:
                await a.connect()
            assert secret not in str(exc_info.value)

    async def test_connect_fails_fast_on_configure_error(self):
        async with MockOmniServer(
            reject_configure={"event": "error", "code": "unsupported_tool_transport", "message": "inline url rejected"}
        ) as server:
            a = PyAIOmniAdapter(api_key="test-api-key-12345", log=ev.EventLog(ev.Clock()), url=server.url)
            with pytest.raises(AdapterError, match="unsupported_tool_transport"):
                await a.connect()

    async def test_connect_rejects_mismatched_audio_out_rate(self):
        async with MockOmniServer(audio_out_rate=8000) as server:
            a = PyAIOmniAdapter(api_key="test-api-key-12345", log=ev.EventLog(ev.Clock()), url=server.url)
            with pytest.raises(AdapterError, match="8000 Hz"):
                await a.connect()

    async def test_client_loop_tool_call_and_send_tool_result_with_mock_tool_server(self):
        tools = MockToolServer("appointments")
        async with MockOmniServer(mode="tool_call") as server:
            a = PyAIOmniAdapter(
                api_key="test-api-key-12345",
                log=ev.EventLog(ev.Clock()),
                url=server.url,
                config=SessionConfig(
                    instructions=tools.system_prompt,
                    first_message=tools.first_message,
                    tools=tools.tool_specs(),
                ),
            )
            async with a:
                for _ in range(8):
                    await a.send_audio(_sine_pcm(24000, 0.02))
                    await asyncio.sleep(0.01)

                # Wait for tool_call event
                deadline = asyncio.get_running_loop().time() + 2.0
                while not a.tool_calls and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                assert len(a.tool_calls) == 1
                call = a.tool_calls[0]
                assert call == {
                    "name": "lookup_patient",
                    "call_id": "call_lookup_01",
                    "arguments": {"phone": "2025550188"},
                }

                # Answer via Cekura's MockToolServer and send_tool_result
                output = tools.call(call["name"], call["arguments"])
                await a.send_tool_result(call["call_id"], output)

                # Wait for post-tool assistant reply
                deadline = asyncio.get_running_loop().time() + 2.0
                while not a.agent_text and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)

            assert len(a.tool_results) == 1
            tool_frames = [m for m in server.received_controls if m.get("type") == "tool_result"]
            assert len(tool_frames) == 1
            assert tool_frames[0]["call_id"] == "call_lookup_01"
            assert tool_frames[0]["result"] == output
            assert "James Carter" in a.agent_text[0]
            assert a.log.first(ev.TOOL_CALL) is not None
            assert a.log.first(ev.TOOL_RESULT) is not None

    async def test_flush_barge_in_cuts_timeline_and_reports_partial_playback_progress(self):
        async with MockOmniServer(mode="barge_in") as server:
            a = PyAIOmniAdapter(
                api_key="test-api-key-12345",
                log=ev.EventLog(ev.Clock()),
                url=server.url,
            )
            async with a:
                # Trigger initial long (2.5s) reply
                for _ in range(8):
                    await a.send_audio(_sine_pcm(24000, 0.02))
                    await asyncio.sleep(0.01)

                deadline = asyncio.get_running_loop().time() + 2.0
                while a.agent_timeline.n_samples == 0 and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                assert a.agent_speaking is True

                # Let ~0.25s of reply play, then barge in with new speech
                await asyncio.sleep(0.25)
                for _ in range(15):
                    await a.send_audio(_sine_pcm(24000, 0.02))
                    await asyncio.sleep(0.01)

                deadline = asyncio.get_running_loop().time() + 2.0
                while a.log.first(ev.AGENT_INTERRUPTED) is None and asyncio.get_running_loop().time() < deadline:
                    await asyncio.sleep(0.01)
                await asyncio.sleep(0.05)

            assert a.log.first(ev.AGENT_INTERRUPTED) is not None
            assert len(a.agent_timeline.cuts) == 1
            assert a.agent_timeline.discarded_s() > 1.0
            assert a.log.last(ev.RESPONSE_DONE).data["status"] == "cancelled"

            acks = [m for m in server.received_controls if m.get("type") == "playback_progress"]
            assert len(acks) == 1
            assert 0 < acks[0]["played_samples"] < int(24000 * 2.5)

    async def test_full_cekura_runner_and_audit_against_mock_omni(self, tmp_path: Path, monkeypatch):
        """Run Cekura's real Runner (ResponseLatency + CallerTranscription) and audit_run."""
        # Build tiny synthetic corpus on disk in tmp_path
        corpus = (
            Corpus(tmp_path / "corpus", "test-0.1")
            .add(
                ClipSpec("open.book", "Hi, I'd like to book an appointment with Doctor Lee, please."),
                ClipSpec("bargein.stop", "Actually, hold on a second."),
            )
            .add_voice(Voice(label="f-us", vendor="synthetic", voice_id="sine"))
        )
        for clip_id, dur in (("open.book", 0.35), ("bargein.stop", 0.35)):
            path = corpus.path_for(clip_id, "f-us")
            # Lead + speech + tail silence so speech_bounds finds exact boundaries
            pcm = (b"\x00\x00" * 1200) + _sine_pcm(24000, dur) + (b"\x00\x00" * 1200)
            write_wav(path, pcm, 24000)

        async with MockOmniServer(mode="echo_reply", reply_audio_s=0.15, wait_for_silence=True) as server:
            monkeypatch.setenv("PYAI_OMNI_URL", server.url)
            spec = RunSpec(
                provider="pyai-omni",
                probes=[ResponseLatency(clip_id="open.book"), CallerTranscription(clip_id="open.book")],
                configs=[TurnDetection("manual"), TurnDetection("server_vad", silence_duration_ms=500)],
                voices=["f-us"],
                repeats=1,
                sentinel=False,
                corpus_root=str(corpus.root),
                out_root=str(tmp_path / "runs"),
                label="mock-omni",
            )
            runner = Runner(spec, corpus, api_key="test-api-key-12345")
            out_dir = await runner.run()

        audit = audit_run(out_dir)
        assert audit["ok"], f"audit failed: {audit['problems']}"
        assert audit["found"] == audit["planned"] == 4

        by_key = {(c.probe, c.config): c for c in runner.cells}
        # Manual cells are cleanly declared exclusions (not errors!)
        assert by_key[("response_latency", "manual")].void.startswith("configuration not supported:")
        assert by_key[("response_latency", "manual")].error is None
        # Server VAD cells passed and measured real latency + caller transcription!
        lat = by_key[("response_latency", "server_vad-500ms")]
        assert lat.verdict == "pass"
        assert lat.values["latency_ms"] is not None
        asr = by_key[("caller_transcription", "server_vad-500ms")]
        assert asr.verdict == "pass"
        assert asr.values["wer"] == 0.0
