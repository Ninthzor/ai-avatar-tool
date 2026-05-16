import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def photo_to_idle_video(
    image_path: Path,
    out_path: Path,
    seconds: int = 4,
    fps: int = 25,
    jitter_sigma: float = 0.5,
) -> Path:
    image_path = Path(image_path)
    out_path = Path(out_path)

    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for: {out_path}")

    rng = np.random.default_rng(seed=42)
    n_frames = seconds * fps
    log.info("Generating idle video: %d frames at %d fps → %s", n_frames, fps, out_path)

    for _ in range(n_frames):
        noise = rng.normal(0, jitter_sigma, frame.shape)
        jittered = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        writer.write(jittered)

    writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Idle video was not created or is empty: {out_path}")

    log.info("Idle video ready: %s", out_path)
    return out_path
