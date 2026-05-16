import logging
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
import huggingface_hub

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
MUSETALK_DIR = ROOT / "external" / "MuseTalk"

# HuggingFace repos and where to place them inside the MuseTalk tree
_HF_MODELS = [
    ("TMElyralab/MuseTalk", "models/musetalkV15"),
    ("stabilityai/sd-vae-ft-mse", "models/sd-vae-ft-mse"),
    ("openai/whisper-tiny", "models/whisper"),
    ("yzd-v/DWPose", "models/dwpose"),
]

_FACEPARSE_DIR = "models/face-parse-bisent"
_FACEPARSE_URL = (
    "https://github.com/TMElyralab/MuseTalk#model-zoo  "
    "(look for face-parse-bisent, hosted on Google Drive)"
)


def ensure_repo() -> None:
    if MUSETALK_DIR.exists():
        return
    log.info("Cloning MuseTalk → %s ...", MUSETALK_DIR)
    result = subprocess.run(
        ["git", "clone", "https://github.com/TMElyralab/MuseTalk", str(MUSETALK_DIR)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to clone MuseTalk:\n{result.stderr}"
        )
    log.info("MuseTalk cloned.")


def ensure_weights() -> None:
    for repo_id, rel_dir in _HF_MODELS:
        local_dir = MUSETALK_DIR / rel_dir
        if local_dir.exists() and any(local_dir.iterdir()):
            log.info("Checkpoint present: %s", rel_dir)
            continue
        log.info("Downloading %s → %s ...", repo_id, local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        huggingface_hub.snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*"],
        )
        log.info("Downloaded: %s", rel_dir)

    faceparse = MUSETALK_DIR / _FACEPARSE_DIR
    if not faceparse.exists() or not any(faceparse.iterdir()):
        raise RuntimeError(
            "face-parse-bisent weights are missing and must be downloaded manually.\n"
            "\n"
            "  1. Open: " + _FACEPARSE_URL + "\n"
            "  2. Download the face-parse-bisent weights from Google Drive.\n"
            "  3. Place the file(s) in:\n"
            "       " + str(faceparse) + "\n"
            "  Then re-run the pipeline."
        )


def write_inference_yaml(video_path: Path, audio_path: Path, run_dir: Path) -> Path:
    yaml_path = run_dir / "musetalk_inference.yaml"
    data = [
        {
            "video_path": video_path.resolve().as_posix(),
            "audio_path": audio_path.resolve().as_posix(),
        }
    ]
    yaml_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")
    log.info("Inference YAML written: %s", yaml_path)
    return yaml_path


def run_inference(
    yaml_path: Path,
    run_dir: Path,
    batch_size: int = 8,
    use_xformers: bool = False,
) -> None:
    result_dir = run_dir / "musetalk"
    result_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_path = shutil.which("ffmpeg") or "ffmpeg"

    cmd = [
        sys.executable, "-m", "scripts.inference",
        "--inference_config", yaml_path.resolve().as_posix(),
        "--result_dir", result_dir.resolve().as_posix(),
        "--unet_model_path", "models/musetalkV15/unet.pth",
        "--unet_config", "models/musetalkV15/musetalk.json",
        "--version", "v15",
        "--ffmpeg_path", ffmpeg_path,
        "--batch_size", str(batch_size),
    ]
    if use_xformers:
        cmd.append("--use_xformers")

    log.info("Running MuseTalk inference (batch_size=%d) ...", batch_size)
    # No capture_output — stream directly to terminal so user sees progress
    result = subprocess.run(cmd, cwd=str(MUSETALK_DIR))

    if result.returncode != 0:
        raise RuntimeError(
            f"MuseTalk inference failed (exit {result.returncode}).\n"
            "\n"
            "  If you saw 'CUDA out of memory' above:\n"
            f"    - Reduce batch size (current: {batch_size}) via --batch-size\n"
            "    - Close other GPU applications and retry\n"
            "\n"
            "  If MuseTalk reported missing weights, check external/MuseTalk/models/\n"
            "  For other errors, see the output above."
        )


def find_output(run_dir: Path) -> Path:
    result_dir = run_dir / "musetalk"
    mp4s = list(result_dir.rglob("*.mp4"))
    if not mp4s:
        raise RuntimeError(
            f"MuseTalk ran successfully but produced no .mp4 in {result_dir}.\n"
            "  Check MuseTalk's output above for clues."
        )
    return max(mp4s, key=lambda p: p.stat().st_mtime)


def run(
    video_path: Path,
    audio_path: Path,
    run_dir: Path,
    batch_size: int = 8,
    use_xformers: bool = False,
) -> Path:
    ensure_repo()
    ensure_weights()
    yaml_path = write_inference_yaml(video_path, audio_path, run_dir)
    run_inference(yaml_path, run_dir, batch_size=batch_size, use_xformers=use_xformers)
    return find_output(run_dir)
