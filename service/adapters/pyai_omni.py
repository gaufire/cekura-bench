"""PyAI Omni over ``/v1/omni`` (wire protocol v2).

Omni is a full-duplex speech-to-speech service on one binary, type-prefixed
WebSocket:

* **Binary framing with a one-byte tag.** Every WebSocket message in both
  directions is binary and starts with a type byte: ``0x01`` = PCM16 LE audio,
  ``0x02`` = plain UTF-8 caller transcript delta (server -> client, not JSON),
  ``0x03`` = UTF-8 JSON control frame.
* **Frame-key asymmetry.** Outbound client -> server control frames are keyed
  strictly on ``type`` (``configure``, ``tool_result``, ``playback_progress``,
  ``session_ending``). Inbound server -> client JSON frames are keyed strictly
  on ``event`` (``hello``, ``session_started``, ``configured``, ``turn``,
  ``flush``, ``caller_transcript``, ``transcript``, ``tool_call``,
  ``audio_segment_start``, ``audio_segment_done``, ``reply_generation_done``,
  ``reply_playback_done``, ``reply_interrupted``, ``reply_failed``, ``error``,
  ``session_end``).
* **Subprotocol auth.** Credentials travel in ``Sec-WebSocket-Protocol`` as
  ``["pyai.v1", "pyai-key.<credential>"]`` rather than in URL query parameters.
  All logs, raw frames, and raised errors scrub the key and sensitive fields.
* **Direct-session admission.** After ``hello``, the client sends one
  ``configure`` frame with ``idle_check_in: "off"`` (so silence/noise probes do
  not receive scheduled check-ins), ``playback_ack: true``, inline ``persona``
  and client-loop ``tools[]``, and waits for ``configured`` before audio begins.
* **Continuous audio, no commit frame.** Omni has no manual commit or typed
  text-turn frame; ``manual`` and ``text`` configurations are declared
  unsupported up front. ``endpointing_ms`` accepts 50-5000 ms, so ``server_vad``
  silence durations map directly onto the wire.
* **Playout-aligned receipts and barge-in.** When ``configured.playback_ack``
  is true, ``playback_progress`` reports only samples actually rendered on the
  reference playout model (``agent_timeline``) -- on segment drain when uncut,
  or at the exact cut instant when ``flush`` interrupts playback.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any

import websockets

from service import events as ev
from service.adapters.base import AdapterError, RealtimeAdapter, SessionConfig, parse_arguments

URL = "wss://api.pyai.com/v1/omni"
URL_ENV = "PYAI_OMNI_URL"
DEFAULT_MODEL = "pyai-omni-realtime"
DEFAULT_VOICE = "stock_dorit_en_us"
CONNECT_TIMEOUT_S = 20.0

TAG_AUDIO = 0x01
TAG_TRANSCRIPT = 0x02
TAG_CONTROL = 0x03

SUPPORTED_INPUT_RATES = (16000, 24000)
ENDPOINTING_MS_BOUNDS = (50, 5000)
REDACTED = "<redacted>"

_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "kb_token",
        "resume_token",
        "authorization",
        "token",
        "secret",
        "password",
        "access_token",
        "bearer",
    }
)
_SENSITIVE_KEY_SUFFIXES = ("_token", "_secret", "_key", "_password")
_SUBPROTOCOL_KEY_RE = re.compile(r"pyai-key\.[^\s,;\"'\]\)]+")
_READ_TOOL_PREFIXES = (
    "lookup_",
    "check_",
    "get_",
    "search_",
    "list_",
    "find_",
    "fetch_",
    "read_",
    "query_",
)


@dataclass
class _AudioSegment:
    """One server-tracked reply audio segment mapped onto ``agent_timeline``."""

    reply_id: str
    segment_id: str
    turn: int | None
    sample_rate: int
    first_chunk: int
    end_chunk: int | None = None
    sent_samples: int | None = None
    acked_samples: int = 0
    done_reported: bool = False


def _infer_side_effect(tool_name: str) -> str:
    """Classify client-loop tools as ``read`` vs ``action`` per Omni's contract.

    Omitting ``side_effect`` makes Omni treat a tool as a state-changing action
    that may ask for caller confirmation before executing. Marking read-only
    lookups explicitly avoids spurious confirmation gates on benchmark lookups.
    """
    lowered = tool_name.lower()
    if lowered.startswith(_READ_TOOL_PREFIXES):
        return "read"
    return "action"


def _parse_audio_rate(spec: Any) -> int | None:
    """Extract sample rate from Omni's ``pcm16@24000`` format string."""
    if not isinstance(spec, str) or "@" not in spec:
        return None
    _, rate_str = spec.rsplit("@", 1)
    try:
        return int(rate_str)
    except ValueError:
        return None


class PyAIOmniAdapter(RealtimeAdapter):
    name = "pyai-omni"
    input_rate = 24000
    output_rate = 24000
    supports_manual_commit = False
    supports_text_modality = False
    emits_vad_events = False

    url = URL

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str,
        log: ev.EventLog,
        config: SessionConfig | None = None,
        input_rate: int | None = None,
        language: str = "en",
        idle_check_in: str = "off",
        playback_ack: bool = True,
        session_label: str | None = None,
        url: str | None = None,
    ) -> None:
        if input_rate is not None:
            if input_rate not in SUPPORTED_INPUT_RATES:
                raise AdapterError(
                    f"{self.name} input_rate must be one of {SUPPORTED_INPUT_RATES}, got {input_rate}"
                )
            self.input_rate = input_rate
        if idle_check_in not in ("auto", "patient", "off"):
            raise AdapterError(f"{self.name} idle_check_in must be auto, patient, or off; got {idle_check_in!r}")
        super().__init__(model=model, api_key=api_key, log=log, config=config)
        self.url = url or os.environ.get(URL_ENV) or self.url
        self.language = language
        self.idle_check_in = idle_check_in
        self.playback_ack = playback_ack
        self.session_label = session_label

        self._ws: websockets.ClientConnection | None = None
        self._configured = asyncio.Event()
        self._configure_error: dict[str, Any] | None = None
        self._playback_ack_enabled = False
        self._seen_reply_lifecycle = False
        self._interrupted_in_reply = False
        self._voice_capabilities: dict[str, Any] | None = None
        self._hello: dict[str, Any] | None = None

        self._caller_deltas: list[str] = []
        self._caller_turn_indices: dict[int, int] = {}
        self._agent_parts: list[str] = []
        self._segments: list[_AudioSegment] = []
        self._active_segment: _AudioSegment | None = None
        self._gen_done_replies: dict[str, int | None] = {}
        self._response_done_emitted: set[str] = set()
        self._tasks: set[asyncio.Task] = set()

    @classmethod
    def unsupported_reason(cls, config: SessionConfig) -> str | None:
        reason = super().unsupported_reason(config)
        if reason:
            return reason
        detection = config.turn_detection
        if detection.mode == "semantic_vad":
            return f"{cls.name} has no separate semantic_vad mode; configure server_vad with endpointing_ms"
        if detection.mode != "server_vad":
            return f"{cls.name} does not support turn_detection mode {detection.mode!r}"
        if detection.threshold is not None or detection.prefix_padding_ms is not None:
            return f"{cls.name} exposes endpointing_ms (50-5000 ms), not numeric VAD threshold or prefix_padding_ms"
        low, high = ENDPOINTING_MS_BOUNDS
        if detection.silence_duration_ms is not None and not low <= detection.silence_duration_ms <= high:
            return f"{cls.name} endpointing_ms must be between {low} and {high} ms"
        return None

    # ── sanitization ─────────────────────────────────────────────────────────

    def _redact(self, text: str) -> str:
        text = _SUBPROTOCOL_KEY_RE.sub(f"pyai-key.{REDACTED}", text)
        if not self._api_key:
            return text
        for form in (
            self._api_key,
            urllib.parse.quote_plus(self._api_key),
            urllib.parse.quote(self._api_key, safe=""),
        ):
            if form:
                text = text.replace(form, REDACTED)
        return text

    def _sanitize(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for key, value in obj.items():
                lowered = str(key).lower()
                if lowered in _SENSITIVE_KEYS or lowered.endswith(_SENSITIVE_KEY_SUFFIXES):
                    cleaned[key] = REDACTED
                else:
                    cleaned[key] = self._sanitize(value)
            return cleaned
        if isinstance(obj, list):
            return [self._sanitize(item) for item in obj]
        if isinstance(obj, tuple):
            return [self._sanitize(item) for item in obj]
        if isinstance(obj, str):
            return self._redact(obj)
        return obj

    def _log_raw(self, payload: Any, direction: str = "in") -> None:
        self.log.raw(self._sanitize(payload), direction=direction)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def _connect_url(self) -> str:
        params: dict[str, str] = {"format": "pcm16", "rate": str(self.input_rate)}
        if self.session_label:
            params["session_label"] = self.session_label
        parsed = urllib.parse.urlsplit(self.url)
        existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        merged = dict(existing)
        merged.update(params)
        merged.pop("api_key", None)  # never put credentials in URL query params
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(merged), parsed.fragment)
        )

    async def connect(self) -> None:
        ws_url = self._connect_url()
        subprotocols = [
            websockets.Subprotocol("pyai.v1"),
            websockets.Subprotocol(f"pyai-key.{self._api_key}"),
        ]
        try:
            self._ws = await websockets.connect(
                ws_url,
                subprotocols=subprotocols,
                open_timeout=CONNECT_TIMEOUT_S,
                max_size=None,
            )
        except Exception as exc:  # noqa: BLE001 -- publish sanitized connect failure
            raise AdapterError(f"{self.name} connect failed: {self._redact(str(exc))}") from None

        try:
            hello = await self._wait_hello()
        except Exception:
            await self._close_socket_quietly()
            raise

        self._hello = self._sanitize(hello)
        self._validate_audio_out(hello.get("audio_out"))
        self.session_id = hello.get("call_id") or hello.get("session_id") or hello.get("request_id") or self.session_id
        self.log.emit(
            ev.SESSION_OPEN,
            session_id=self.session_id,
            model=self.model,
            protocol=hello.get("protocol"),
            audio_in=hello.get("audio_in"),
            audio_out=hello.get("audio_out"),
        )

        self._receiver = asyncio.create_task(self._receive_loop(), name=f"{self.name}-recv")
        self.session_sent = self._configure_payload()
        await self._send_json(self.session_sent)
        try:
            await asyncio.wait_for(self._configured.wait(), CONNECT_TIMEOUT_S)
        except asyncio.TimeoutError as exc:
            await self.close()
            raise AdapterError(f"{self.name} never acknowledged configure") from exc

        if self._configure_error is not None:
            err = self._sanitize(self._configure_error)
            await self.close()
            raise AdapterError(f"{self.name} refused configure: {err}")
        if self.closed.is_set() and self.session_ack is None:
            raise AdapterError(f"{self.name} closed before acknowledging configure")
        if self.session_ack:
            self._validate_audio_out(self.session_ack.get("audio_out"))

    async def _wait_hello(self) -> dict[str, Any]:
        assert self._ws is not None
        deadline = asyncio.get_running_loop().time() + CONNECT_TIMEOUT_S
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise AdapterError(f"{self.name} never sent hello")
            try:
                raw = await asyncio.wait_for(self._ws.recv(), remaining)
            except asyncio.TimeoutError as exc:
                raise AdapterError(f"{self.name} never sent hello") from exc
            except Exception as exc:  # noqa: BLE001
                raise AdapterError(f"{self.name} closed before hello: {self._redact(str(exc))}") from None

            if not isinstance(raw, (bytes, bytearray, memoryview)):
                self._log_raw({"unexpected_text": str(raw)[:400]})
                raise AdapterError(f"{self.name} sent unexpected text frame before hello")
            frame = bytes(raw)
            if not frame or frame[0] != TAG_CONTROL:
                raise AdapterError(f"{self.name} sent non-control frame (tag={frame[0] if frame else None}) before hello")
            payload = json.loads(frame[1:].decode("utf-8"))
            self._log_raw(payload)
            event = payload.get("event")
            if event == "hello":
                return payload
            if event == "session_started":
                self.session_id = (
                    payload.get("call_id") or payload.get("session_id") or payload.get("request_id") or self.session_id
                )
                continue
            if event == "error":
                raise AdapterError(f"{self.name} refused the session: {self._sanitize(payload)}")

    def _validate_audio_out(self, audio_out: Any) -> None:
        rate = _parse_audio_rate(audio_out)
        if rate is not None and rate != self.output_rate:
            raise AdapterError(
                f"{self.name} negotiated output rate {rate} Hz ({audio_out!r}), expected {self.output_rate} Hz"
            )

    def _configure_payload(self) -> dict[str, Any]:
        config = self.config
        persona = config.instructions
        if config.first_message:
            # Seed the opening line into persona state rather than configure.greeting:
            # greeting would be spoken aloud at turn 0 before the caller speaks.
            opening_note = (
                f'Conversation state: You have already opened the call with: "{config.first_message}" '
                "Do not repeat that opening greeting; respond directly to the caller's request."
            )
            persona = f"{persona}\n\n{opening_note}" if persona else opening_note

        payload: dict[str, Any] = {
            "type": "configure",
            "language": self.language,
            "idle_check_in": self.idle_check_in,
            "playback_ack": self.playback_ack,
        }
        if persona:
            payload["persona"] = persona
        if config.voice:
            payload["voice_id"] = config.voice
        if config.turn_detection.silence_duration_ms is not None:
            payload["endpointing_ms"] = config.turn_detection.silence_duration_ms
        if config.tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "execution": "client",
                    "side_effect": _infer_side_effect(t.name),
                }
                for t in config.tools
            ]
        return payload

    async def _close_socket_quietly(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._ws is not None and not self.closed.is_set():
            try:
                await self._send_json({"type": "session_ending"})
            except Exception:  # noqa: BLE001
                pass
        if self._receiver:
            self._receiver.cancel()
            try:
                await self._receiver
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._receiver = None
        await self._close_socket_quietly()
        self._flush_caller_deltas()
        self._flush_agent_text()
        self._on_agent_audio_done(reason="close")
        self.closed.set()
        self.log.emit(ev.SESSION_CLOSED, by="harness")

    # ── sending ──────────────────────────────────────────────────────────────

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        if "type" not in payload:
            raise AdapterError(f"{self.name} outbound control frame must be keyed on 'type', got {sorted(payload)}")
        self._log_raw(payload, direction="out")
        wire = bytes([TAG_CONTROL]) + json.dumps(payload, separators=(",", ":")).encode("utf-8")
        await self._ws.send(wire)

    async def _send_audio_chunk(self, pcm: bytes) -> None:
        if self._ws is None:
            raise AdapterError("not connected")
        # Not logged to raw.jsonl: PCM lives in caller.wav and caller_timeline.
        await self._ws.send(bytes([TAG_AUDIO]) + pcm)

    async def _commit(self) -> None:
        raise AdapterError(f"{self.name} has no manual commit")

    async def _send_tool_result(self, call_id: str, output: Any) -> None:
        await self._send_json({"type": "tool_result", "call_id": call_id, "result": output})

    def _spawn_playback_progress(
        self,
        segment: _AudioSegment,
        played_samples: int,
        delay_s: float = 0.0,
        *,
        unless_cut: bool = False,
    ) -> None:
        cuts = len(self.agent_timeline.cuts)

        async def send() -> None:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            if unless_cut and len(self.agent_timeline.cuts) != cuts:
                return
            if self.closed.is_set() or self._ws is None:
                return
            if played_samples < 0 or (played_samples <= segment.acked_samples and segment.done_reported):
                return
            segment.acked_samples = max(segment.acked_samples, played_samples)
            if segment.sent_samples is not None and played_samples >= segment.sent_samples:
                segment.done_reported = True
            try:
                await self._send_json(
                    {
                        "type": "playback_progress",
                        "reply_id": segment.reply_id,
                        "segment_id": segment.segment_id,
                        "played_samples": played_samples,
                    }
                )
            except Exception as exc:  # noqa: BLE001 -- never kill receive loop on ack send failure
                self.log.emit(ev.SESSION_ERROR, error=f"playback_progress not sent: {self._redact(repr(exc))}")

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(send(), name=f"{self.name}-playback-{segment.segment_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ── receiving ────────────────────────────────────────────────────────────

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for message in self._ws:
                self._handle_wire_message(message)
            self.log.emit(ev.SESSION_CLOSED, by="provider", code=self._ws.close_code, reason=self._ws.close_reason)
            self.closed.set()
            if not self._configured.is_set():
                self._configured.set()
        except websockets.ConnectionClosed:
            self.log.emit(ev.SESSION_CLOSED, code=self._ws.close_code, reason=self._ws.close_reason)
            self.closed.set()
            if not self._configured.is_set():
                self._configured.set()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.log.emit(ev.SESSION_ERROR, error=self._redact(repr(exc)))
            self.closed.set()
            if not self._configured.is_set():
                self._configured.set()

    def _handle_wire_message(self, message: str | bytes | bytearray | memoryview) -> None:
        if isinstance(message, (bytes, bytearray, memoryview)):
            frame = bytes(message)
            if not frame:
                return
            tag, body = frame[0], frame[1:]
            if tag == TAG_AUDIO:
                if body:
                    self._handle_audio(body)
            elif tag == TAG_TRANSCRIPT:
                self._handle_transcript_delta(body.decode("utf-8", errors="replace"))
            elif tag == TAG_CONTROL:
                payload = json.loads(body.decode("utf-8"))
                self._handle(payload)
            else:
                self._log_raw({"tag": hex(tag), "bytes": len(body)})
        else:
            # Omni v2 uses binary frames exclusively; log unexpected text frames cleanly.
            self._log_raw({"unexpected_text": str(message)[:500]})
            self.log.emit(ev.SESSION_ERROR, error=f"unexpected text frame: {self._redact(str(message)[:200])}")

    def _handle_audio(self, pcm: bytes) -> None:
        self._on_agent_audio(pcm)
        if self._active_segment is not None:
            self._active_segment.end_chunk = len(self.agent_timeline.chunks)

    def _handle_transcript_delta(self, delta: str) -> None:
        if not delta:
            return
        self._log_raw({"tag": "0x02", "text": delta})
        self._caller_deltas.append(delta)

    def _handle(self, payload: dict[str, Any]) -> None:
        self._log_raw(payload)
        kind = payload.get("event", "")

        if kind == "hello":
            self._hello = self._sanitize(payload)
            self.session_id = (
                payload.get("call_id") or payload.get("session_id") or payload.get("request_id") or self.session_id
            )
        elif kind == "session_started":
            self.session_id = (
                payload.get("call_id") or payload.get("session_id") or payload.get("request_id") or self.session_id
            )
        elif kind == "configured":
            self.session_ack = self._sanitize(payload)
            self.session_id = (
                payload.get("call_id") or payload.get("session_id") or payload.get("request_id") or self.session_id
            )
            self._playback_ack_enabled = bool(payload.get("playback_ack"))
            self._configured.set()
            self.log.emit(
                ev.SESSION_CONFIGURED,
                turn_detection=self.config.turn_detection.label,
                endpointing_ms=payload.get("endpointing_ms"),
                idle_check_in=payload.get("idle_check_in"),
                voice_id=payload.get("voice_id"),
                language_active=payload.get("language_active"),
                playback_ack=self._playback_ack_enabled,
            )
        elif kind == "caller_transcript":
            text = (payload.get("text") or "").strip()
            if not text:
                return
            turn = payload.get("turn")
            replaces_turn = payload.get("replaces_turn")
            if isinstance(replaces_turn, int) and replaces_turn in self._caller_turn_indices:
                idx = self._caller_turn_indices[replaces_turn]
                self.caller_text[idx] = text
                if isinstance(turn, int):
                    self._caller_turn_indices[turn] = idx
            else:
                self.caller_text.append(text)
                if isinstance(turn, int):
                    self._caller_turn_indices[turn] = len(self.caller_text) - 1
            self._caller_deltas.clear()
            self.log.emit(
                ev.CALLER_TRANSCRIPT,
                text=text,
                turn=turn,
                replaces_turn=replaces_turn,
                source="caller_transcript",
            )
        elif kind == "transcript":
            if payload.get("role") == "assistant":
                text = (payload.get("text") or "").strip()
                if text:
                    self._agent_parts.append(text)
                    # When playback/reply lifecycle events are not active, flush final
                    # assistant advisories immediately so closed-loop callers can route.
                    if payload.get("final") and not self._playback_ack_enabled and not self._seen_reply_lifecycle:
                        self._flush_agent_text()
        elif kind == "turn":
            role = payload.get("role")
            if role == "assistant":
                self._flush_caller_deltas()
                self._interrupted_in_reply = False
            elif role == "user":
                self._flush_agent_text()
        elif kind == "audio_segment_start":
            self._seen_reply_lifecycle = True
            self._interrupted_in_reply = False
            segment = _AudioSegment(
                reply_id=str(payload.get("reply_id", "")),
                segment_id=str(payload.get("segment_id", "")),
                turn=payload.get("turn"),
                sample_rate=int(payload.get("sample_rate") or self.output_rate),
                first_chunk=len(self.agent_timeline.chunks),
            )
            self._segments.append(segment)
            self._active_segment = segment
        elif kind == "audio_segment_done":
            self._seen_reply_lifecycle = True
            reply_id = str(payload.get("reply_id", ""))
            segment_id = str(payload.get("segment_id", ""))
            segment = self._find_segment(reply_id, segment_id)
            if segment is not None:
                segment.end_chunk = len(self.agent_timeline.chunks)
                sent_samples = payload.get("sent_samples")
                if isinstance(sent_samples, int) and sent_samples >= 0:
                    segment.sent_samples = sent_samples
                if self._active_segment is segment:
                    self._active_segment = None
                if self._playback_ack_enabled and segment.sent_samples is not None:
                    self._schedule_segment_ack(segment)
            if reply_id in self._gen_done_replies and reply_id not in self._response_done_emitted:
                self._finish_reply(reply_id, self._gen_done_replies[reply_id])
        elif kind == "reply_generation_done":
            self._seen_reply_lifecycle = True
            reply_id = str(payload.get("reply_id", ""))
            turn = payload.get("turn")
            self._gen_done_replies[reply_id] = turn
            self._flush_agent_text()
            # Production Omni can emit reply_generation_done while the final segment's
            # PCM chunks are still in transit; wait for that segment's audio_segment_done
            # before emitting AGENT_AUDIO_END / RESPONSE_DONE so multi-segment replies
            # produce a single AGENT_AUDIO_START..AGENT_AUDIO_END pair.
            if self._active_segment is None or self._active_segment.reply_id != reply_id:
                self._finish_reply(reply_id, turn)
        elif kind == "reply_playback_done":
            self._seen_reply_lifecycle = True
            reply_id = str(payload.get("reply_id", ""))
            if reply_id and reply_id not in self._response_done_emitted:
                self._finish_reply(reply_id, payload.get("turn"))
            self._flush_agent_text()
        elif kind == "flush":
            self._handle_flush(payload)
        elif kind == "reply_interrupted":
            self._seen_reply_lifecycle = True
            reply_id = str(payload.get("reply_id", ""))
            if reply_id:
                self._response_done_emitted.add(reply_id)
            if not self._interrupted_in_reply:
                self._on_agent_interrupted()
            self._interrupted_in_reply = False
            self._flush_agent_text()
            self.log.emit(
                ev.RESPONSE_DONE,
                status="cancelled",
                reply_id=reply_id or None,
                turn=payload.get("turn"),
                usage=None,
            )
        elif kind == "reply_failed":
            self._seen_reply_lifecycle = True
            reply_id = str(payload.get("reply_id", ""))
            if reply_id:
                self._response_done_emitted.add(reply_id)
            self._on_agent_audio_done(reason="failed")
            self._flush_agent_text()
            self.log.emit(
                ev.SESSION_ERROR,
                error={"event": "reply_failed", "reply_id": reply_id or None, "turn": payload.get("turn")},
            )
            self.log.emit(
                ev.RESPONSE_DONE,
                status="failed",
                reply_id=reply_id or None,
                turn=payload.get("turn"),
                usage=None,
            )
        elif kind == "tool_call":
            record = {
                "name": payload.get("name", ""),
                "call_id": payload.get("call_id", ""),
                "arguments": parse_arguments(payload.get("arguments")),
            }
            self.tool_calls.append(record)
            self.log.emit(ev.TOOL_CALL, **record)
        elif kind == "voice_capabilities":
            self._voice_capabilities = self._sanitize(payload)
        elif kind == "error":
            err = self._sanitize(
                {
                    "code": payload.get("code"),
                    "message": payload.get("message"),
                    "call_id": payload.get("call_id"),
                }
            )
            self.log.emit(ev.SESSION_ERROR, error=err)
            if not self._configured.is_set():
                self._configure_error = err
                self._configured.set()
        elif kind == "session_end":
            self._flush_caller_deltas()
            self._flush_agent_text()
            self._on_agent_audio_done(reason="session_end")
            self.closed.set()

    def _finish_reply(self, reply_id: str, turn: int | None) -> None:
        if reply_id:
            self._response_done_emitted.add(reply_id)
        self._on_agent_audio_done(reason="reply_generation_done")
        self._flush_agent_text()
        self.log.emit(
            ev.RESPONSE_DONE,
            status="completed",
            reply_id=reply_id or None,
            turn=turn,
            usage=None,
        )

    def _find_segment(self, reply_id: str, segment_id: str) -> _AudioSegment | None:
        for segment in reversed(self._segments):
            if segment.reply_id == reply_id and segment.segment_id == segment_id:
                return segment
        return self._active_segment

    def _segment_drain_time(self, segment: _AudioSegment) -> float | None:
        stop = segment.end_chunk if segment.end_chunk is not None else len(self.agent_timeline.chunks)
        if stop <= segment.first_chunk:
            return None
        return self.agent_timeline.playout_span(stop - 1)[1]

    def _schedule_segment_ack(self, segment: _AudioSegment) -> None:
        assert segment.sent_samples is not None
        drain_at = self._segment_drain_time(segment)
        delay = 0.0 if drain_at is None else max(0.0, drain_at - self.log.clock.now())
        self._spawn_playback_progress(segment, segment.sent_samples, delay, unless_cut=True)

    def _segment_played_samples(self, segment: _AudioSegment) -> int:
        """Samples of ``segment`` rendered on ``agent_timeline`` (after any cut)."""
        stop = segment.end_chunk if segment.end_chunk is not None else len(self.agent_timeline.chunks)
        if stop <= segment.first_chunk:
            return 0
        played_s = sum(
            max(0.0, end - start)
            for idx in range(segment.first_chunk, stop)
            for start, end in (self.agent_timeline.playout_span(idx),)
        )
        samples = int(round(played_s * segment.sample_rate))
        if segment.sent_samples is not None:
            samples = min(samples, segment.sent_samples)
        else:
            max_received = sum(self.agent_timeline.chunks[i].n_samples for i in range(segment.first_chunk, stop))
            samples = min(samples, max_received)
        return max(0, samples)

    def _handle_flush(self, _payload: dict[str, Any]) -> None:
        self._interrupted_in_reply = True
        self._on_agent_interrupted()
        if self._playback_ack_enabled:
            for segment in self._segments:
                if segment.done_reported:
                    continue
                played = self._segment_played_samples(segment)
                if played > segment.acked_samples or segment is self._active_segment:
                    self._spawn_playback_progress(segment, played, delay_s=0.0, unless_cut=False)
                segment.done_reported = True
        self._active_segment = None
        self._flush_agent_text()

    def _flush_caller_deltas(self) -> None:
        """Fallback when an older revision emits 0x02 deltas without caller_transcript."""
        if not self._caller_deltas:
            return
        text = " ".join("".join(self._caller_deltas).split())
        self._caller_deltas.clear()
        if text:
            self.caller_text.append(text)
            self.log.emit(ev.CALLER_TRANSCRIPT, text=text, source="0x02_delta")

    def _flush_agent_text(self) -> None:
        if not self._agent_parts:
            return
        text = " ".join(part for part in self._agent_parts if part)
        self._agent_parts.clear()
        if text:
            self.agent_text.append(text)
            self.log.emit(ev.AGENT_TRANSCRIPT, text=text)

    @property
    def transcripts_pending(self) -> bool:
        """Omni delivers caller and assistant transcripts in-band over the WebSocket."""
        return False

    def state(self) -> dict[str, Any]:
        state = super().state()
        state["session"]["endpoint"] = self.url
        state["session"]["language"] = self.language
        state["session"]["idle_check_in_requested"] = self.idle_check_in
        state["session"]["playback_ack_requested"] = self.playback_ack
        state["session"]["playback_ack_active"] = self._playback_ack_enabled
        if self._hello is not None:
            state["session"]["hello"] = self._hello
        if self._voice_capabilities is not None:
            state["session"]["voice_capabilities"] = self._voice_capabilities
        return state
