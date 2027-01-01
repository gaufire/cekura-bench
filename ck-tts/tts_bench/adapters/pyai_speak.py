"""PyAI Speak over HTTP streaming (``POST /v1/audio/speech``): one request per utterance.

Sends the full text in one JSON request (``model``, ``voice``, ``input``,
``response_format: "pcm"``, ``sample_rate``, ``stream: true``) and streams back
raw 16-bit signed little-endian mono PCM chunk-by-chunk. Handles arbitrary HTTP
chunk boundaries with single-byte alignment so timelines only ever receive whole
16-bit samples.
"""

from __future__ import annotations

from typing import Any, ClassVar

from tts_bench.adapters.openai_tts import OpenAITTSAdapter


class PyAISpeakHTTPAdapter(OpenAITTSAdapter):
    name: ClassVar[str] = "pyai-speak"
    native_rates: ClassVar[tuple[int, ...]] = (8000, 16000, 22050, 24000, 44100, 48000)
    base = "https://api.pyai.com"
    speech_path = "/v1/audio/speech"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stray: dict[str, bytes] = {}

    def _prewarm_url(self) -> str:
        return f"{self.base}/v1/models"

    def _request_args(self, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "voice": self.config.voice,
            "input": text,
            "response_format": "pcm",
            "sample_rate": self.config.sample_rate,
            "stream": True,
        }
        if self.config.speed is not None:
            payload["speed"] = self.config.speed
        self.log.raw({**payload, "input": f"<{len(text)} chars>"}, direction="out")
        return {"json": payload}

    def _on_audio(self, context_id: str, pcm: bytes) -> None:
        data = self._stray.pop(context_id, b"") + pcm
        if len(data) % 2:
            self._stray[context_id], data = data[-1:], data[:-1]
        if data:
            super()._on_audio(context_id, data)

    def _on_done(self, context_id: str, **meta: Any) -> None:
        if self._stray.pop(context_id, b""):
            self._on_error(context_id, "the stream ended inside a 16-bit sample")
            return
        super()._on_done(context_id, **meta)
