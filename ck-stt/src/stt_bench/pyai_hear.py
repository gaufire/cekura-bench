"""PyAI Hear v3 streaming STT over WebSocket (`protocol=pyai-hear-v1`).

Wire contract from https://docs.pyai.com/guides/streaming-stt and probed live
against wss://api.pyai.com/v1/audio/transcriptions/stream:

- Auth travels via WebSocket subprotocol (`pyai.v1`, `pyai-key.<PYAI_API_KEY>`),
  never in the logged URL query string.
- On connect, the server emits `config_ack` with the applied `endpointing_ms`,
  `session_id`, and `warnings` (must be empty).
- Audio is sent as raw binary PCM16 mono frames (16 kHz, 20 ms = 640 bytes).
- Server emits bare JSON event frames keyed by `utterance_id`:
  `partial` (provisional hypothesis), `partial_stable` (informational stable
  prefix), `speech_final` (end-of-utterance pre-final), `final` (authoritative
  formatted utterance transcript), `usage` (session metering), and `error` /
  `transcript_gap` (faults).
- Explicit manual finalization sends `{"type": "commit"}` at speech end; the
  server replies with `speech_final` + `final` (`endpoint_reason: "client_commit"`).
  Closing the WebSocket (`1000`) flushes any pending final and ends the session.
"""
import asyncio
import contextlib
import json
from urllib.parse import urlencode

from websockets.asyncio.client import connect

from . import provider_protocol as shared
from .credentials import redact
from .streaming import stream_audio

ENDPOINT = 'wss://api.pyai.com/v1/audio/transcriptions/stream'
PROTOCOL = 'pyai-hear-v1'
INFORMATIONAL = ('partial_stable', 'usage')


def validate(config):
    expected = dict(
        model='pyai-hear',
        endpoint=ENDPOINT,
        protocol=PROTOCOL,
        language='en',
        sample_rate=16000,
        encoding='pcm16',
        channels=1,
        frame_ms=20,
        interim_results=True,
        finalization='manual_at_speech_end',
        completion_basis='clean_close_after_commit',
        finalize_ack_supported=False,
        requires_final_only_completion=True,
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'PyAI Hear requires {key}={value!r}')
    ep = config.get('endpointing_ms')
    if not isinstance(ep, (int, float)) or not 100 <= ep <= 5000:
        raise ValueError('PyAI Hear requires endpointing_ms between 100 and 5000')
    timeout = config.get('ready_timeout_seconds')
    if not isinstance(timeout, (int, float)) or not 0 < timeout <= 30:
        raise ValueError('PyAI Hear requires a ready timeout between 0 and 30 seconds')
    return config


def query_url(config):
    params = {
        'protocol': config['protocol'],
        'model': config['model'],
        'language': config['language'],
        'sample_rate': config['sample_rate'],
        'encoding': config['encoding'],
        'interim_results': 'true' if config['interim_results'] else 'false',
        'endpointing_ms': int(config['endpointing_ms']),
    }
    return config['endpoint'] + '?' + urlencode(params)


def connection(config, key):
    # API key is passed only via Sec-WebSocket-Protocol, never in the URL.
    return query_url(config), ['pyai.v1', f'pyai-key.{key}']


class Protocol(shared.Protocol):
    def __init__(self, config):
        super().__init__(config)
        self.session_id = None
        self.utterance_order = {}
        self._next_order = 0

    def _key(self, utterance_id):
        if not isinstance(utterance_id, str) or not utterance_id:
            raise shared.ProviderError('PyAI Hear sent an event without utterance_id')
        if utterance_id not in self.utterance_order:
            self.utterance_order[utterance_id] = self._next_order
            self._next_order += 1
        return self.utterance_order[utterance_id]

    def audio(self, frame):
        return frame

    def finalize(self):
        return {'type': 'commit'}

    def finish(self, frames):
        return None

    def feed(self, message):
        super().feed(message)
        if not isinstance(message, dict):
            raise shared.ProviderError('Unexpected PyAI Hear event shape')
        kind = message.get('type')
        if kind == 'error':
            raise shared.ProviderError(f"PyAI Hear error: {message.get('code') or message.get('message')}")
        if kind == 'transcript_gap':
            raise shared.ProviderError(f"PyAI Hear transcript gap: {message.get('code')}")
        if self.terminal:
            raise shared.ProviderError('PyAI Hear sent an event after session close')
        if kind == 'config_ack':
            warnings = message.get('warnings')
            sid = message.get('session_id')
            applied_ep = message.get('endpointing_ms')
            if not isinstance(sid, str) or not sid or not isinstance(warnings, list):
                raise shared.ProviderError('Invalid PyAI Hear config_ack')
            if warnings:
                raise shared.ProviderError(f'PyAI Hear rejected config with warnings: {warnings}')
            if applied_ep is not None and abs(float(applied_ep) - float(self.config['endpointing_ms'])) > 1.0:
                raise shared.ProviderError('PyAI Hear applied a different endpointing_ms')
            self.ready = True
            self.session_id = sid
            return
        if kind in INFORMATIONAL:
            return
        if kind in ('partial', 'speech_final', 'final'):
            text = message.get('text', '')
            if not isinstance(text, str):
                raise shared.ProviderError(f'PyAI Hear sent non-text {kind} payload')
            key = self._key(message.get('utterance_id'))
            if kind == 'final':
                self.put(key, text, True)
                if self.requested and (message.get('endpoint_reason') == 'client_commit' or not self.ack):
                    self.ack = True
            else:
                # Preserve committed finals if an out-of-order partial arrives late.
                if key not in self.finals:
                    self.put(key, text, False)
            return
        raise shared.ProviderError(f'Unexpected PyAI Hear event type: {kind!r}')

    def snapshot(self):
        keys = sorted(set(self.finals) | set(self.partials))
        join = lambda texts: ' '.join(' '.join(texts[k].split()) for k in keys if k in texts and texts[k].strip())
        final = join(self.finals)
        partial = join(self.partials)
        combined = join({**self.partials, **self.finals})
        return dict(
            text=combined,
            final_text=final,
            partial_text=partial,
            provisional=bool(partial),
            reconstruction_status='unsupported_order_or_overlap' if self.unsupported else 'supported',
        )


async def exchange(ws, pcm, speech_frames, config, log, secret=''):
    protocol = Protocol(config)
    ready = asyncio.Event()
    receiver = sender = None

    async def receive():
        async for raw in ws:
            at = log.now()
            if not isinstance(raw, str):
                raise shared.ProviderError('PyAI Hear sent a binary event; JSON text frames are expected')
            try:
                message = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise shared.ProviderError('PyAI Hear sent invalid JSON') from exc
            log.emit('provider_message', at=at, message=redact(message, secret))
            protocol.feed(message)
            if protocol.ready:
                ready.set()

    async def wait_for(signal, timeout, purpose):
        waiter = asyncio.create_task(signal.wait())
        try:
            finished, _ = await asyncio.wait(
                {waiter, receiver}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if receiver in finished and not signal.is_set():
                await receiver
                raise shared.ProviderError(f'PyAI Hear closed before {purpose}')
            if not signal.is_set():
                raise TimeoutError(f'PyAI Hear {purpose} timed out')
        finally:
            waiter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await waiter

    async def send_audio(frame):
        await ws.send(protocol.audio(frame))

    async def finalize(t0):
        protocol.requested = True
        command = protocol.finalize()
        log.emit('finalize_requested', t0_seconds=t0, message=command)
        await ws.send(json.dumps(command))
        log.emit('finalize_sent', t0_seconds=t0, message=command)

    try:
        receiver = asyncio.create_task(receive())
        await wait_for(ready, config['ready_timeout_seconds'], 'config_ack')
        log.emit(
            'model_accepted',
            model=config['model'],
            verification='stt_endpoint_config_ack',
            session_id=protocol.session_id,
        )
        sender = asyncio.create_task(
            stream_audio(pcm, speech_frames, send_audio, finalize, log, sample_rate=config['sample_rate'])
        )
        finished, _ = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        if receiver in finished and not sender.done():
            await receiver
            raise shared.ProviderError('PyAI Hear closed before all audio was sent')
        await sender
        protocol.closing = True
        log.emit('close_stream_requested')
        await ws.close()
        await asyncio.wait_for(receiver, config['close_timeout_seconds'])
        protocol.terminal = True
        log.emit('provider_terminal', basis=config['completion_basis'])
    except TimeoutError:
        log.emit('close_stream_timeout')
        raise
    finally:
        for task in (sender, receiver):
            if task is not None and not task.done():
                task.cancel()
        for task in (sender, receiver):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task


async def transcribe(pcm, speech_frames, config, key, log):
    url, subprotocols = connection(config, key)
    log.emit('connection_requested', url=url)
    async with connect(
        url,
        subprotocols=subprotocols,
        open_timeout=15,
        close_timeout=5,
        max_size=8 * 1024 * 1024,
    ) as ws:
        log.emit('connection_open', request_id=ws.response.headers.get('x-request-id'))
        await exchange(ws, pcm, speech_frames, config, log, secret=key)


def replay(events, config, cutoff=float('inf')):
    snap, result = shared.replay(events, config, cutoff, protocol_factory=Protocol)
    result['model_verification_basis'] = 'stt_endpoint_config_ack; pyai-hear-v1'
    result['finalize_latency_status'] = (
        'observed' if result['finalize_ack_received_seconds'] is not None else 'no_reply_to_finalize'
    )
    return snap, result
