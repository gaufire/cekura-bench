"""PyAI Hear v3 streaming STT fixtures and local WebSocket tests. No provider hosts."""
import asyncio
import json
from pathlib import Path

import pytest
from websockets.asyncio.server import serve

from stt_bench import full_benchmark, pyai_hear
from stt_bench.credentials import credential
from stt_bench.providers import reduce_events, transcript_at, validate
from stt_bench.streaming import EventLog, read_events
from stt_bench.turn_batch import OPT_IN
from stt_bench.turn_metrics import transcript_timeline
from stt_bench.turn_runner import validate_profile


def config():
    return json.loads(Path('config/models/pyai-hear.json').read_text())


def config_ack(endpointing_ms=800.0, warnings=None, session_id='sess_fixture'):
    return {
        'type': 'config_ack',
        'endpointing_ms': endpointing_ms,
        'effective_floor_ms': endpointing_ms,
        'effective_ceiling_ms': 1500.0,
        'score_interval_ms': 80.0,
        'warnings': [] if warnings is None else warnings,
        'session_id': session_id,
    }


def partial(text, utt='utt_1', t_ms=400):
    return {'type': 'partial', 'text': text, 'utterance_id': utt, 't_ms': t_ms, 'session_id': 'sess_fixture'}


def speech_final(text, utt='utt_1', reason='client_commit'):
    return {
        'type': 'speech_final',
        'text': text,
        'detected_language': 'en',
        'utterance_id': utt,
        'audio_ms': 1000.0,
        'endpoint_reason': reason,
    }


def final(text, utt='utt_1', reason='client_commit'):
    return {
        'type': 'final',
        'text': text,
        'detected_language': 'en',
        'utterance_id': utt,
        'audio_ms': 1000.0,
        'endpoint_reason': reason,
    }


def event(value, at):
    return {'kind': 'provider_message', 'time_seconds': at, 'message': value}


def session(*messages, finalize_at=0.2, close_at=1.2):
    c = config()
    events = [
        dict(kind='model_accepted', time_seconds=0.06, model=c['model']),
        dict(kind='speech_end', time_seconds=finalize_at),
        dict(kind='finalize_requested', time_seconds=finalize_at),
        dict(kind='audio_complete', time_seconds=close_at),
        dict(kind='close_stream_requested', time_seconds=close_at),
    ]
    events += [event(m, at) for at, m in messages]
    return sorted(events, key=lambda e: e['time_seconds'])


def test_config_connection_and_credentials():
    c = validate(config())
    assert credential('pyai', {'PYAI_API_KEY': 'sk_test_fixture'}, None) == ('sk_test_fixture', 'PYAI_API_KEY')
    url, subprotocols = pyai_hear.connection(c, 'sk_test_fixture')
    assert url.startswith('wss://api.pyai.com/v1/audio/transcriptions/stream?')
    assert 'sk_test_fixture' not in url
    assert 'protocol=pyai-hear-v1' in url
    assert 'encoding=pcm16' in url
    assert 'sample_rate=16000' in url
    assert subprotocols == ['pyai.v1', 'pyai-key.sk_test_fixture']
    for key, bad_val in [
        ('model', 'pyai-hear-old'),
        ('protocol', 'legacy'),
        ('sample_rate', 24000),
        ('encoding', 'mulaw'),
        ('endpointing_ms', 50),
        ('finalize_ack_supported', True),
    ]:
        with pytest.raises(ValueError):
            validate(dict(c, **{key: bad_val}))


def test_turn_profile_is_the_model_config_with_controlled_turn_fields():
    profile = json.loads(Path('config/profiles/private-turns-v1/pyai-hear.json').read_text())
    assert {k: v for k, v in profile.items() if k in config()} == config()
    assert profile['turn_finalization_class'] == 'controlled'
    assert profile['base_config'] == 'config/models/pyai-hear.json'
    validate_profile(profile)
    assert 'pyai-hear' in OPT_IN and 'pyai-hear' in full_benchmark.FULL_MODELS


def test_replay_times_commit_and_handles_multi_utterance_order():
    c = config()
    events = session(
        (0.05, config_ack()),
        (0.10, partial('hello', utt='u1')),
        (0.15, final('Hello there.', utt='u1', reason='peak_te_early')),
        (0.18, partial('confirm', utt='u2')),
        (0.28, speech_final('Confirmation 4829.', utt='u2')),
        (0.281, {'type': 'partial_stable', 'text': 'Confirmation four eight two nine.', 'utterance_id': 'u2'}),
        (0.282, final('Confirmation 4829.', utt='u2', reason='client_commit')),
        (1.25, {'type': 'usage', 'product': 'hear', 'audio_seconds': 2.0}),
    )
    events.append(dict(kind='provider_terminal', time_seconds=1.26))
    snap = transcript_at(events, 0.19, c)
    assert snap['final_text'] == 'Hello there.'
    assert snap['partial_text'] == 'confirm'
    assert snap['provisional'] is True
    result = reduce_events(events, c)
    assert result['transcript'] == 'Hello there. Confirmation 4829.'
    assert result['transcript_complete'] and result['model_verified']
    assert result['finalize_latency_ms'] == pytest.approx(82.0)
    assert result['finalize_latency_status'] == 'observed'
    assert [s['text'] for s in full_benchmark.final_snapshots(events, c)] == [
        '',
        'Hello there.',
        'Hello there. Confirmation 4829.',
    ]
    assert transcript_timeline(events, c)[-1]['text'] == 'Hello there. Confirmation 4829.'


def test_config_ack_warnings_and_errors_fail_closed():
    c = config()
    p = pyai_hear.Protocol(c)
    with pytest.raises(pyai_hear.shared.ProviderError):
        p.feed(config_ack(warnings=['clamped_to_range']))
    p2 = pyai_hear.Protocol(c)
    p2.feed(config_ack())
    with pytest.raises(pyai_hear.shared.ProviderError):
        p2.feed({'type': 'error', 'code': 'rate_limited', 'message': 'busy'})
    with pytest.raises(pyai_hear.shared.ProviderError):
        p2.feed({'type': 'transcript_gap', 'utterance_id': 'u1', 'code': 'redaction_unavailable'})


def test_local_websocket_exchange_streams_pcm_commits_and_closes(tmp_path):
    c = config()
    seen_binary = []
    seen_text = []

    async def handler(ws):
        await ws.send(json.dumps(config_ack()))
        async for msg in ws:
            if isinstance(msg, bytes):
                seen_binary.append(len(msg))
                if len(seen_binary) == 2:
                    await ws.send(json.dumps(partial('Hello', utt='u1')))
            else:
                payload = json.loads(msg)
                seen_text.append(payload)
                if payload.get('type') == 'commit':
                    await ws.send(json.dumps(speech_final('Hello world.', utt='u1')))
                    await ws.send(json.dumps(final('Hello world.', utt='u1')))

    async def run():
        async with serve(handler, '127.0.0.1', 0, subprotocols=['pyai.v1']) as server:
            port = server.sockets[0].getsockname()[1]
            pcm = b'\x01\x00' * (320 * 5) + b'\x00\x00' * (320 * 50)  # 5 speech + 50 silence frames @ 16kHz
            log_path = tmp_path / 'events.jsonl'
            log = EventLog(log_path)
            try:
                async with pyai_hear.connect(f'ws://127.0.0.1:{port}', subprotocols=['pyai.v1', 'pyai-key.secret']) as ws:
                    await pyai_hear.exchange(ws, pcm, 5, c, log, secret='secret')
            finally:
                log.close()
            return read_events(log_path)

    events = asyncio.run(run())
    assert len(seen_binary) == 55  # 5 speech frames + 50 silence frames
    assert seen_text == [{'type': 'commit'}]
    result = reduce_events(events, c)
    assert result['transcript'] == 'Hello world.'
    assert result['transcript_complete'] and result['model_verified']
    assert result['finalize_latency_status'] == 'observed'
