import logging
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
OUTPUTS = ROOT / "outputs"


def gpu_check() -> None:
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        print("  Ensure your CUDA driver and a CUDA-enabled PyTorch build are installed.")
        print("  See README.md → Setup for the correct pip install command.")
        sys.exit(1)

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)

    print(f"GPU:  {props.name}")
    print(f"VRAM: {vram_gb:.1f} GB")
    print(f"CUDA: {torch.version.cuda}")

    if vram_gb < 8:
        print("WARNING: VRAM < 8 GB — MuseTalk requires at least 8 GB. Expect OOM errors.")
    elif vram_gb >= 10:
        print("OK: VRAM >= 10 GB — optimal for this pipeline.")


def setup_logging(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def new_run_dir(base: Path = OUTPUTS) -> Path:
    run_dir = base / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
