import importlib.util
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger(__name__)

_whisper_model = None  # lazy singleton — loaded once on first reference transcription


def _f5_available() -> bool:
    return importlib.util.find_spec("f5_tts") is not None


def _transcribe(wav_path: Path) -> str:
    global _whisper_model
    try:
        import whisper
    except ImportError:
        raise RuntimeError(
            "openai-whisper is not installed.\n"
            "  Run: pip install openai-whisper"
        )
    if _whisper_model is None:
        log.info("Loading Whisper tiny for reference-voice transcription ...")
        _whisper_model = whisper.load_model("tiny")
    result = _whisper_model.transcribe(str(wav_path), fp16=False)
    return result["text"].strip()


def _resolve_reference(reference_voice: Path | None) -> Path:
    if reference_voice is not None:
        ref = Path(reference_voice)
        if not ref.exists():
            raise FileNotFoundError(f"Reference voice WAV not found: {ref}")
        return ref

    default = Path(__file__).parent.parent / "inputs" / "default_voice.wav"
    if not default.exists():
        raise FileNotFoundError(
            "No reference voice is available. F5-TTS requires a reference WAV for voice cloning.\n"
            "\n"
            "  Option A — record a default voice (5 seconds from your microphone):\n"
            "    ffmpeg -f dshow -i audio=\"Microphone\" -t 5 inputs/default_voice.wav\n"
            "\n"
            "  Option B — pass an existing WAV on the command line:\n"
            "    python run.py ... --voice path/to/your/voice.wav"
        )
    return default


def _synthesize_f5(text: str, out_wav: Path, reference_voice: Path | None) -> None:
    import subprocess

    ref = _resolve_reference(reference_voice)
    log.info("Transcribing reference voice (%s) ...", ref.name)
    ref_text = _transcribe(ref)
    log.info("Reference transcript: %r", ref_text[:100])

    tmp_dir = out_wav.parent / "_f5_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "f5_tts.infer.infer_cli",
        "--model", "F5TTS_v1_Base",
        "--ref_audio", str(ref),
        "--ref_text", ref_text,
        "--gen_text", text,
        "--output_dir", str(tmp_dir),
    ]

    log.info("Running F5-TTS synthesis ...")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")

    if result.returncode != 0:
        stderr = result.stderr or ""
        stdout = result.stdout or ""
        if "out of memory" in stderr.lower():
            raise RuntimeError(
                "CUDA OOM during F5-TTS synthesis.\n"
                "  Close other GPU-heavy applications and retry."
            )
        raise RuntimeError(
            f"F5-TTS failed (exit {result.returncode}):\n"
            f"STDERR:\n{stderr[-2000:]}\n"
            f"STDOUT:\n{stdout[-500:]}"
        )

    # F5-TTS writes a WAV into tmp_dir; find the newest one
    wavs = sorted(tmp_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime)
    if not wavs:
        raise RuntimeError(
            f"F5-TTS exited cleanly but produced no WAV in {tmp_dir}.\n"
            f"Stdout:\n{result.stdout[-500:]}"
        )
    wavs[-1].rename(out_wav)

    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise RuntimeError(f"TTS output WAV is empty: {out_wav}")

    log.info("F5-TTS synthesis done in %.1f s → %s", time.time() - t0, out_wav)


def _synthesize_pyttsx3(text: str, out_wav: Path) -> None:
    try:
        import pyttsx3
    except ImportError:
        raise RuntimeError("Neither f5-tts nor pyttsx3 is installed. Cannot synthesize speech.")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    engine = pyttsx3.init()
    engine.save_to_file(text, str(out_wav))
    engine.runAndWait()
    log.info("pyttsx3 fallback audio saved: %s", out_wav)


def synthesize(
    text: str,
    out_wav: Path,
    reference_voice: Path | None = None,
) -> Path:
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if _f5_available():
        _synthesize_f5(text, out_wav, reference_voice)
    else:
        log.warning(
            "f5-tts is not installed — falling back to pyttsx3 "
            "(offline TTS, no voice cloning, lower quality). "
            "Run 'pip install f5-tts' for full quality."
        )
        _synthesize_pyttsx3(text, out_wav)

    return out_wav
