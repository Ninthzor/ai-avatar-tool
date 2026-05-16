# ai-avatar-tool

Self-hosted talking-head video generator. Takes a portrait photo + text script and outputs a lip-synced MP4.

**Pipeline:** portrait → idle video (OpenCV) → speech (F5-TTS) → lip-sync (MuseTalk) → optional enhancement (CodeFormer) → final MP4 (FFmpeg)

**License note:** F5-TTS weights are CC-BY-NC and MuseTalk weights are for research use. Output videos inherit these restrictions — do not use this pipeline commercially without obtaining appropriate licenses.

---

## Prerequisites

Install these before setting up the Python environment:

**FFmpeg** (required — must be on PATH):
```
winget install Gyan.FFmpeg
```
Restart your shell after installation.

**Git** — standard Windows install from https://git-scm.com

**Python 3.11 or 3.12** — required. Python 3.13+ is not supported by the ML dependencies (mmcv/mmpose). Install from [python.org](https://www.python.org/downloads/).

**CUDA driver** — make sure your driver supports the CUDA version you'll use (11.8 or 12.1).

---

## Setup

```bash
# 1. Create and activate a virtual environment (use py -3.11 or py -3.12 explicitly)
py -3.11 -m venv venv
venv\Scripts\activate

# 2. Install PyTorch with CUDA support — pick ONE:

# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install -r requirements.txt
```

---

## Default voice

F5-TTS requires a reference voice WAV for voice cloning. There are no built-in speakers.

**Record 5 seconds from your microphone** (run once):
```bash
ffmpeg -f dshow -i audio="Microphone" -t 5 inputs/default_voice.wav
```
Replace `"Microphone"` with your device name if needed (`ffmpeg -list_devices true -f dshow -i dummy` lists devices).

This file is gitignored. Without it (and without `--voice`), the pipeline will error with a clear message.

---

## First run

```bash
python run.py \
  --image   inputs/portrait.jpg \
  --script  inputs/script.txt \
  --output  outputs/final.mp4
```

**On the first run the pipeline will automatically:**
- Clone MuseTalk (~200 MB) into `external/MuseTalk/`
- Download model weights (~3 GB total):
  - MuseTalk UNet checkpoint (`TMElyralab/MuseTalk`)
  - SD VAE (`stabilityai/sd-vae-ft-mse`)
  - Whisper tiny (`openai/whisper-tiny`)
  - DWPose (`yzd-v/DWPose`)
- Download F5-TTS base model (~1.3 GB, cached by the f5-tts package)
- Download Whisper tiny via openai-whisper (~75 MB, cached separately in `~/.cache/whisper`)

Allow 10–20 minutes on a fast connection for the initial download.

---

## Manual step — face-parse-bisent

MuseTalk needs two weight files that cannot be downloaded automatically. Run this once before your first pipeline run:

```bash
pip install gdown
python -m gdown 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O external/MuseTalk/models/face-parse-bisent/79999_iter.pth
curl -L https://download.pytorch.org/models/resnet18-5c106cde.pth -o external/MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth
```

If the pipeline still raises `face-parse-bisent weights are missing`, confirm both files exist in `external/MuseTalk/models/face-parse-bisent/`.

---

## With voice cloning and face enhancement

```bash
python run.py \
  --image   inputs/portrait.jpg \
  --script  inputs/script.txt \
  --voice   inputs/reference_voice.wav \
  --enhance \
  --output  outputs/final.mp4
```

`--voice` — any clean WAV file; the cloned voice will match its timbre.

`--enhance` — runs CodeFormer (fidelity 0.7) after MuseTalk. First run clones the CodeFormer repo and downloads ~500 MB of weights. Adds significant processing time and ~2 GB VRAM peak.

---

## Expected output

Each run creates a timestamped folder under `outputs/`:

```
outputs/
  20240516-143022/
    idle.mp4          Stage 1 — idle portrait loop
    speech.wav        Stage 2 — synthesised speech
    musetalk/         Stage 3 — MuseTalk output folder
    enhanced.mp4      Stage 4 — CodeFormer output (if --enhance)
    run.log           Full run log
outputs/final.mp4     Final assembled video (your --output path)
```

---

## Common errors

| Error | Fix |
|---|---|
| `CUDA is not available` | Install the correct PyTorch CUDA wheel (see Setup). Confirm your CUDA driver is up to date. |
| `CUDA out of memory` during MuseTalk | Try `--batch-size 4`. Close other GPU applications. |
| `CUDA out of memory` during F5-TTS | Close other GPU applications. F5-TTS uses ~4 GB. |
| `ffmpeg not found on PATH` | Run `winget install Gyan.FFmpeg` then restart shell. |
| `face-parse-bisent weights are missing` | Run the two download commands in the Manual step section above. |
| `No reference voice available` | Record `inputs/default_voice.wav` or pass `--voice`. |
| F5-TTS `ModuleNotFoundError` | Run `pip install f5-tts` in the active venv. |
| F5-TTS segfaults (exit 3221225477) | Python 3.13+ is not supported. Recreate the venv with Python 3.11 or 3.12. |
| `No module named 'mmpose'` or `'mmcv'` | Run `pip install mmengine mmpose` in the active venv. |
| CodeFormer setup fails on `basicsr` | Ensure Visual C++ Build Tools are installed (`winget install Microsoft.VisualStudio.2022.BuildTools`). |

---

## GPU memory guide (RTX 3060 12 GB)

| Stage | VRAM peak | Notes |
|---|---|---|
| Stage 1 — OpenCV | < 0.1 GB | CPU only |
| Stage 2 — F5-TTS | ~4 GB | Whisper tiny adds ~0.5 GB for transcription |
| Stage 3 — MuseTalk (batch 8) | ~6–8 GB | Safe default. Use batch 16 if VRAM is free. |
| Stage 4 — CodeFormer | ~2 GB additional | Skippable; enable with `--enhance` |

Stages run sequentially, so VRAM is not stacked across them.

---

## All flags

```
python run.py
  --image    PATH    Portrait image (JPG/PNG) [required]
  --script   PATH    Text script file (.txt) [required]
  --output   PATH    Output MP4 path [required]
  --voice    PATH    Reference voice WAV for cloning [default: inputs/default_voice.wav]
  --enhance          Run CodeFormer face enhancement [off by default]
  --batch-size N     MuseTalk batch size [default: 8]
  --xformers         Enable xformers in MuseTalk [off by default; test before enabling]
```
