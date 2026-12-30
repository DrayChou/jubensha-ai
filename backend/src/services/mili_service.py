"""Local mili-tts service adapter (Chinese, offline, 24 kHz -> MP3)."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, AsyncGenerator, Dict

from .base_tts import BaseTTSService, TTSRequest, TTSResponse
from .local_speech import mili_tts_synthesize

logger = logging.getLogger(__name__)


class MiliTTSService(BaseTTSService):
    """mili-tts 本地中文 TTS；通过 ffmpeg 输出 MP3 以兼容现有音频存储。"""

    def __init__(self, command: str | None = None, voice: str | None = None, speed: float = 1.0, **kwargs):
        super().__init__()
        self.command = command or os.environ.get("MILI_TTS_CMD") or str(Path.home() / "Models/mili-tts/mili-tts-zh")
        self.default_voice = voice or os.environ.get("MILI_TTS_VOICE") or "SSB0005"
        self.speed = float(speed or os.environ.get("MILI_TTS_SPEED", "1.0"))

    def _voice_ids(self) -> list[str]:
        model_dir = Path(os.environ.get("MILI_MODEL_DIR", "~/Models/mili-tts/base/model")).expanduser()
        config_path = model_dir / "config.json"
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            voices = data.get("voices")
            if isinstance(voices, list) and voices:
                return [str(item) for item in voices]
        except Exception:
            pass
        return [self.default_voice]

    async def get_voice_list(self) -> Dict[str, Any]:
        voices = [
            {
                "voice_id": voice_id,
                "voice_name": voice_id,
                "description": ["mili-tts local Chinese voice"],
            }
            for voice_id in self._voice_ids()
        ]
        return {
            "success": True,
            "data": {"system_voice": voices, "voice_cloning": []},
        }

    def _synthesize_sync(self, request: TTSRequest) -> tuple[bytes, int]:
        voice = request.voice or self.default_voice
        speed = float(request.speed) if request.speed is not None else self.speed
        with tempfile.TemporaryDirectory(prefix="jubensha-mili-") as tmp:
            wav_path = Path(tmp) / "speech.wav"
            mp3_path = Path(tmp) / "speech.mp3"
            mili_tts_synthesize(
                request.text,
                wav_path,
                voice=voice,
                speed=speed,
                command=self.command,
            )
            convert = subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path),
                 "-codec:a", "libmp3lame", "-b:a", "128k", str(mp3_path)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            if convert.returncode != 0 or not mp3_path.is_file():
                raise RuntimeError(f"ffmpeg mp3 conversion failed: {(convert.stderr or '').strip()[-300:]}")
            return mp3_path.read_bytes(), 24000

    async def text_to_speech(self, request: TTSRequest) -> TTSResponse:
        audio_bytes, sample_rate = await asyncio.to_thread(self._synthesize_sync, request)
        return TTSResponse(
            audio_data=base64.b64encode(audio_bytes).decode("ascii"),
            format="mp3",
            sample_rate=sample_rate,
        )

    async def synthesize_stream(self, request: TTSRequest) -> AsyncGenerator[Dict[str, Any], None]:  # type: ignore
        try:
            response = await self.text_to_speech(request)
            yield {"audio": response.audio_data, "format": response.format}
            yield {"end": True}
        except Exception as exc:  # noqa: BLE001 - surface a stable error field
            logger.error("mili-tts synthesis failed: %s", exc)
            yield {"error": str(exc), "end": True}
