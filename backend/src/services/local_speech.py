"""Optional local speech backends shared by the local voice projects.

TinyASR: offline ASR via ``tinyasr-run`` (Apache-2.0).
mili-tts: offline Chinese TTS via the ``mili-tts-zh`` wrapper (Apache-2.0).

All paths are configurable through environment variables:
  TINYASR_BIN, TINYASR_MODEL_DIR, TINYASR_MODEL, TINYASR_VAD,
  TINYASR_THREADS, TINYASR_BEAM, MILI_TTS_CMD, MILI_TTS_VOICE, MILI_TTS_SPEED
"""
from __future__ import annotations

import array
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


def _path_from_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def tinyasr_paths() -> tuple[Path, Path, Path]:
    model_dir = _path_from_env("TINYASR_MODEL_DIR", "~/Models/tinyasr")
    binary = _path_from_env("TINYASR_BIN", str(model_dir / "tinyasr-run"))
    model = _path_from_env("TINYASR_MODEL", str(model_dir / "zh.tzf"))
    vad = _path_from_env("TINYASR_VAD", str(model_dir / "silero_vad.onnx"))
    return binary, model, vad


def tinyasr_status() -> tuple[bool, str | None]:
    binary, model, vad = tinyasr_paths()
    if not binary.is_file():
        return False, f"TinyASR binary not found: {binary}"
    if not os.access(binary, os.X_OK):
        return False, f"TinyASR binary is not executable: {binary}"
    if not model.is_file():
        return False, f"TinyASR model not found: {model}"
    if not vad.is_file():
        return False, f"TinyASR VAD model not found: {vad}"
    return True, None


def tinyasr_available() -> bool:
    return tinyasr_status()[0]


def mili_tts_command() -> Path:
    return _path_from_env("MILI_TTS_CMD", "~/Models/mili-tts/mili-tts-zh")


def mili_tts_status() -> tuple[bool, str | None]:
    cmd = mili_tts_command()
    if not cmd.is_file():
        return False, f"mili-tts command not found: {cmd}"
    if not os.access(cmd, os.X_OK):
        return False, f"mili-tts command is not executable: {cmd}"
    return True, None


def mili_tts_available() -> bool:
    return mili_tts_status()[0]


def normalize_asr_text(text: str) -> str:
    """TinyASR emits token-separated text; join Chinese tokens naturally."""
    text = (text or "").strip()
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[，。！？；：、,.!?;:])", "", text)
    text = re.sub(r"(?<=[，。！？；：、,.!?;:])\s+(?=[\u4e00-\u9fff])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def pcm16_to_f32le(pcm16: bytes) -> bytes:
    samples = array.array("h")
    samples.frombytes(pcm16)
    if sys.byteorder != "little":
        samples.byteswap()
    floats = array.array("f", (sample / 32768.0 for sample in samples))
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


def _normalize_language(language: str | None, model: Path) -> str:
    """Map common tags to TinyASR's model language names.

    A zh model accepts ``zh-Hans`` / ``zh-Hant``. If a custom model expects
    another language (or one of several), set ``TINYASR_LANGUAGE`` explicitly.
    """
    override = os.environ.get("TINYASR_LANGUAGE")
    if override:
        return override
    value = (language or "zh").strip().lower()
    if value in {"zh", "zh-cn", "zh-hans", "zh-sg", "zh-hans-cn"}:
        return "zh-Hans"
    if value in {"zh-tw", "zh-hk", "zh-hant", "zh-mo", "zh-hant-tw"}:
        return "zh-Hant"
    return language or "zh"


def _run_tinyasr_f32(f32_path: Path, language: str) -> str:
    binary, model, vad = tinyasr_paths()
    ok, reason = tinyasr_status()
    if not ok:
        raise RuntimeError(reason)
    threads = str(os.environ.get("TINYASR_THREADS", "4"))
    beam = str(os.environ.get("TINYASR_BEAM", "4"))
    command = [str(binary), str(model), str(vad), _normalize_language(language, model), str(f32_path), threads, beam]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except OSError as exc:
        raise RuntimeError(f"failed to launch TinyASR: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("TinyASR timed out after 180s") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-400:]
        raise RuntimeError(f"TinyASR failed (exit {result.returncode}): {detail}")
    transcript = ""
    for line in result.stdout.splitlines():
        match = re.search(r"(?:^|\s)text=(.*)$", line)
        if match:
            transcript = match.group(1)
    return normalize_asr_text(transcript)


def tinyasr_transcribe_f32_file(f32_path: str | Path, language: str = "zh") -> str:
    return _run_tinyasr_f32(Path(f32_path), language)


def tinyasr_transcribe_pcm16(pcm16: bytes, sample_rate: int = 16000, language: str = "zh") -> str:
    if sample_rate != 16000:
        raise ValueError(f"TinyASR requires 16 kHz PCM, got {sample_rate}")
    handle = tempfile.NamedTemporaryFile(suffix=".f32", delete=False)
    try:
        with handle:
            handle.write(pcm16_to_f32le(pcm16))
        return _run_tinyasr_f32(Path(handle.name), language)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def decode_audio_to_f32le(path: str | Path, sample_rate: int = 16000) -> bytes:
    source = Path(path).expanduser()
    if source.suffix.lower() == ".wav":
        try:
            with wave.open(str(source), "rb") as handle:
                if (
                    handle.getnchannels() == 1
                    and handle.getsampwidth() == 2
                    and handle.getframerate() == sample_rate
                    and handle.getcomptype() == "NONE"
                ):
                    return pcm16_to_f32le(handle.readframes(handle.getnframes()))
        except (wave.Error, OSError):
            pass
    command = [
        os.environ.get("FFMPEG_BIN", "ffmpeg"),
        "-v", "error", "-i", str(source),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=600, check=False)
    except OSError as exc:
        raise RuntimeError(f"failed to launch ffmpeg for audio decode: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"audio decode failed ({source.name}): {detail}")
    return result.stdout


def tinyasr_transcribe_file(path: str | Path, language: str = "zh") -> str:
    f32 = decode_audio_to_f32le(path)
    handle = tempfile.NamedTemporaryFile(suffix=".f32", delete=False)
    try:
        with handle:
            handle.write(f32)
        return _run_tinyasr_f32(Path(handle.name), language)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def tinyasr_transcribe_np(audio, sample_rate: int = 16000, language: str = "zh") -> str:
    import numpy as np
    array_audio = np.asarray(audio, dtype=np.float32)
    if array_audio.ndim > 1:
        array_audio = array_audio[:, 0]
    if sample_rate != 16000:
        raise ValueError(f"TinyASR requires 16 kHz audio, got {sample_rate}")
    pcm16 = np.clip(array_audio, -1.0, 1.0)
    pcm16 = (pcm16 * 32767).astype(np.int16)
    return tinyasr_transcribe_pcm16(pcm16.tobytes(), 16000, language)


def normalize_tts_speed(value) -> float:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return 1.0
    return max(0.5, min(2.0, speed))


def mili_tts_synthesize(
    text: str,
    output_path: str | Path,
    *,
    voice: str | None = None,
    speed: float | None = None,
    timeout: int = 180,
    command: str | Path | None = None,
) -> Path:
    if command is not None:
        command_path = Path(command).expanduser()
        if not command_path.is_file() or not os.access(command_path, os.X_OK):
            raise RuntimeError(f"mili-tts command not found or not executable: {command_path}")
    else:
        ok, reason = mili_tts_status()
        if not ok:
            raise RuntimeError(reason)
        command_path = mili_tts_command()
    if not text or not text.strip():
        raise ValueError("mili-tts text is empty")
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    selected_voice = voice or os.environ.get("MILI_TTS_VOICE") or None
    selected_speed = speed if speed is not None else float(os.environ.get("MILI_TTS_SPEED", "1.0"))
    command = [str(command_path), "--text", text, "--output", str(target), "--speed", str(selected_speed)]
    if selected_voice:
        command += ["--voice", str(selected_voice)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    except OSError as exc:
        raise RuntimeError(f"failed to launch mili-tts: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"mili-tts timed out after {timeout}s") from exc
    if result.returncode != 0 or not target.is_file():
        detail = (result.stderr or result.stdout or "").strip()[-400:]
        raise RuntimeError(f"mili-tts failed (exit {result.returncode}): {detail}")
    return target
