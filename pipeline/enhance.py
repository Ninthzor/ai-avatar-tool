import logging
import shutil
import subprocess
import sys
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
CODEFORMER_DIR = ROOT / "external" / "CodeFormer"
_SETUP_SENTINEL = CODEFORMER_DIR / ".setup_done"


def ensure_repo() -> None:
    if CODEFORMER_DIR.exists():
        return
    log.info("Cloning CodeFormer → %s ...", CODEFORMER_DIR)
    result = subprocess.run(
        ["git", "clone", "https://github.com/sczhou/CodeFormer", str(CODEFORMER_DIR)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to clone CodeFormer:\n{result.stderr}")
    log.info("CodeFormer cloned.")


def _first_run_setup() -> None:
    if _SETUP_SENTINEL.exists():
        return

    log.info("Running CodeFormer first-time setup (this may take a few minutes) ...")

    steps = [
        ([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], "pip install"),
        ([sys.executable, "basicsr/setup.py", "develop"], "basicsr develop"),
        ([sys.executable, "scripts/download_pretrained_models.py", "facelib"], "download facelib"),
        ([sys.executable, "scripts/download_pretrained_models.py", "CodeFormer"], "download CodeFormer"),
    ]
    for cmd, label in steps:
        log.info("  CodeFormer setup: %s ...", label)
        result = subprocess.run(cmd, cwd=str(CODEFORMER_DIR), capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"CodeFormer setup step '{label}' failed:\n{result.stderr[-800:]}"
            )

    _SETUP_SENTINEL.touch()
    log.info("CodeFormer setup complete.")


def enhance(video_path: Path, out_path: Path, fidelity: float = 0.7) -> Path:
    video_path = Path(video_path)
    out_path = Path(out_path)

    ensure_repo()
    _first_run_setup()

    log.info("Running CodeFormer enhancement (fidelity=%.1f) on %s ...", fidelity, video_path.name)
    cmd = [
        sys.executable, "inference_codeformer.py",
        "-w", str(fidelity),
        "--input_path", str(video_path.resolve()),
    ]

    result = subprocess.run(cmd, cwd=str(CODEFORMER_DIR), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"CodeFormer failed (exit {result.returncode}):\n{result.stderr[-800:]}"
        )

    # CodeFormer writes results under external/CodeFormer/results/
    # Find the newest MP4 in the results tree
    results_root = CODEFORMER_DIR / "results"
    mp4s = sorted(results_root.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if not mp4s:
        raise RuntimeError(
            f"CodeFormer ran but produced no .mp4 under {results_root}.\n"
            f"Stderr:\n{result.stderr[-500:]}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mp4s[-1], out_path)
    log.info("Enhanced video saved: %s", out_path)
    return out_path
