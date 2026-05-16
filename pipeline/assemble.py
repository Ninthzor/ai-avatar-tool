import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


def mux(video_path: Path, audio_path: Path, out_path: Path) -> Path:
    video_path = Path(video_path)
    audio_path = Path(audio_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg not found on PATH.\n"
            "  Install with:  winget install Gyan.FFmpeg\n"
            "  Then restart your shell."
        )

    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(out_path),
    ]

    log.info("Muxing → %s", out_path)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg muxing failed:\n{result.stderr[-800:]}")

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Output video is missing or empty: {out_path}")

    log.info("Final video ready: %s", out_path)
    return out_path
