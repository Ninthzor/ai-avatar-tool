import argparse
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AI avatar video generation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --image inputs/portrait.jpg --script inputs/script.txt --output outputs/final.mp4
  python run.py --image inputs/portrait.jpg --script inputs/script.txt --voice inputs/voice.wav --enhance --output outputs/final.mp4
""",
    )
    p.add_argument("--image", required=True, type=Path,
                   help="Portrait image (JPG or PNG)")
    p.add_argument("--script", required=True, type=Path,
                   help="Text script file (.txt)")
    p.add_argument("--voice", type=Path, default=None,
                   help="Reference voice WAV for cloning (optional; defaults to inputs/default_voice.wav)")
    p.add_argument("--enhance", action="store_true",
                   help="Run CodeFormer face enhancement pass (optional, slower)")
    p.add_argument("--output", required=True, type=Path,
                   help="Output video path (.mp4)")
    p.add_argument("--batch-size", type=int, default=8, dest="batch_size",
                   help="MuseTalk batch size — reduce if you hit CUDA OOM (default: 8)")
    p.add_argument("--xformers", action="store_true",
                   help="Enable xformers memory optimisation in MuseTalk (opt-in; test before enabling)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from pipeline import utils, photo_to_video, tts, musetalk_runner, enhance, assemble

    utils.gpu_check()
    run_dir = utils.new_run_dir()
    utils.setup_logging(run_dir)

    log.info("Run directory: %s", run_dir)
    t_start = time.time()

    # Stage 1 — portrait -> idle video
    log.info("=== Stage 1: Photo -> Idle Video ===")
    idle_mp4 = photo_to_video.photo_to_idle_video(args.image, run_dir / "idle.mp4")

    # Stage 2 — text -> speech
    log.info("=== Stage 2: TTS (F5-TTS) ===")
    script_text = args.script.read_text(encoding="utf-8").strip()
    speech_wav = tts.synthesize(script_text, run_dir / "speech.wav", reference_voice=args.voice)

    # Stage 3 — lip-sync
    log.info("=== Stage 3: MuseTalk Lip-Sync ===")
    musetalk_mp4 = musetalk_runner.run(
        idle_mp4, speech_wav, run_dir,
        batch_size=args.batch_size,
        use_xformers=args.xformers,
    )

    # Stage 4 — optional face enhancement
    if args.enhance:
        log.info("=== Stage 4: CodeFormer Enhancement ===")
        video_for_mux = enhance.enhance(musetalk_mp4, run_dir / "enhanced.mp4")
    else:
        video_for_mux = musetalk_mp4

    # Stage 5 — final assembly
    log.info("=== Stage 5: FFmpeg Assembly ===")
    assemble.mux(video_for_mux, speech_wav, args.output)

    elapsed = time.time() - t_start
    log.info("Done in %.1f s. Output: %s", elapsed, args.output.resolve())


if __name__ == "__main__":
    main()
