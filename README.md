# Match 2 — Optical Character Recognition (+1,200 League points)

Status: **points-only** (prizes closed; verified live on the LabLab event
page, 2026-11-24). League deadline for everything: **Dec 1, 2026, 1:00 PM CST**.
Full contract: [CONTRACT.md](CONTRACT.md).

## What it does

Reads the text in an image — US and Chinese license plates, stop signs,
speed limit signs, advisory speed plaques, work-zone/warning signs — under
noise, blur, glare, low light and off-axis angles, and writes the graded
string per image: `{"text": "...", "confidence": ...}`.

## Design

- **Primary engine: Qwen3-VL-4B-Instruct** (transformers on the base image's
  ROCm torch). A vision-language model reads degraded text far more
  robustly than a classical OCR pipeline, and the approach is validated on
  this exact harness by a competitor's Qwen3-VL entry (0.2–0.4 s/image,
  ~18 GiB peak VRAM on MI300X). We use the 4B, not their 8B, for extra
  headroom against the 30 s/image budget.
- **Resident server + thin client.** The harness runs
  `python3 /app/app.py --input-image ...` as a fresh process per image, and
  no VLM loads inside 30 s. The container entrypoint therefore starts
  `agent/server.py` once — it loads the model inside the 10 min startup
  budget, and its VRAM residency satisfies the 1–48 GiB GPU-use gate.
  `app.py` polls `/health`, asks the server, and only falls back to an
  in-process RapidOCR read if the server is unreachable. `app.py` **always
  writes a valid output JSON** — one bad image never zeroes the run.
- **Fallback / local engine: RapidOCR** (PaddleOCR models on ONNX Runtime).
  CPU-fast, strong on Chinese plates, and the engine the local eval harness
  runs. In the container it is the guarantee behind the server.
- **Preprocessing variants** (`agent/preprocess.py`): raw, enhance
  (upscale + CLAHE + unsharp), denoise, glare-suppression. Every variant is
  read; the best-confidence read wins. Degradations differ per image, so no
  single cleanup is trusted alone.
- **Brief-rule post-processing** (`agent/postprocess.py`): lines joined
  top-to-bottom with single spaces; US plate banners/slogans dropped
  (exact-match list + alpha-line-next-to-a-plate-core heuristic); Chinese
  province character + letter kept; sign words kept; nothing added — no
  labels, prefixes or units.

## Layout

```
app.py               contract entry point (thin client + fallback)
entrypoint.sh        starts the resident server, keeps the container alive
Dockerfile           single stage FROM the mandated ROCm base (never squash)
requirements.txt     container deps (base provides torch + PIL)
requirements-local.txt  CPU-only deps for the local eval harness
agent/
  ocr_engine.py      Qwen3-VL backend (GPU) + RapidOCR backend (CPU)
  preprocess.py      degradation variants
  postprocess.py     brief transcription rules + normalization
  pipeline.py        variants -> engine -> assembly
  server.py          resident model server (127.0.0.1:8077)
tests/
  make_samples.py    synthetic 10-image set mirroring the brief's samples
  run_local_eval.py  exact-match-after-normalization scoring, fails loudly
  expected.json      ground truth for the samples
  results/           local eval output
```

## Local check (CPU, no GPU)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
.venv/bin/python tests/make_samples.py
.venv/bin/python tests/run_local_eval.py
```

The synthetic samples are clean-font renders — they validate plumbing,
formats and rules, **not** graded-set performance. The graded set is
deliberately harder and hidden.

## Container build & test (GPU turn — sequenced behind Matches 4 and 3)

```bash
docker build -t match2-ocr:dev .
docker run --rm --device=/dev/kfd --device=/dev/dri match2-ocr:dev   # server loads
# then, per image:
docker exec <cid> python3 /app/app.py --input-image /app/input/image_01.png
```

Pre-submission checks from the brief: `docker history` base-layer identity
and uncompressed size ≤ 60 GiB; PNG + JPEG + TIFF runs inside the per-image
budget; VRAM 1–48 GiB during the run (`rocm-smi --showmeminfo vram`).

## Submission (NOT done — Brett's tap, later turn)

Push the image to a public registry and submit the image reference via the
event Team Dashboard. **Do not commit the image reference to a public
repository. No secrets in the image.**
