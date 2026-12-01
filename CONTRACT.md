# Match 2 — OCR — Submission Contract (extracted)

Sources: official "AMD AI League — Match 1 & 2 Challenge Brief" PDF
(`hidden_files/match1-2-challenge-brief-official.pdf`, extracted in
`hidden_files/points-sweep-prep-2026-11-16.md`), and the public LabLab event
page re-verified live on **2026-11-24**: Match 2 card reads
**"Closed · points only"**, "Optical Character Recognition", **Build 1,200 pts**;
FAQ: *"I missed a match. Can I still do it? — Yes. Closed Matches remain
playable for points only."* League ends **Dec 1, 2026, 1:00 PM CST**.

## Packaging (three hard gates — failing any one scores ZERO overall)

1. Image built on the mandated base image — checked by layer identity.
   Multi-stage builds are fine if the FINAL stage starts from the mandated
   base. **Never squash/flatten** (destroys layer identity → rejected).
   Extra deps go in `requirements.txt`.
   - Base: `rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0`
     (ships torch + PIL only — no transformers/vLLM preinstalled)
2. Image size: **max 60 GiB uncompressed**.
3. Container starts and processes every image within the time limits.

## Layout (harness-enforced paths)

- `/app` — application code, including `app.py`
- `/app/requirements.txt` — dependencies, if any
- `/models` — model weights shipped in the image (optional; weights may
  instead be downloaded at run time — outbound network exists during
  evaluation, and the solution's own code must do the download)

## Invocation / output

- `python3 /app/app.py --input-image /app/input/image_01.png` — a script,
  not a service. The harness runs it per image.
- Output: `/app/output/<input-name>_output.json` per image.
- JSON: `{ "text": "7ABC123", "confidence": 0.94 }`
  - `text` (string, required) — what is graded: "The characters read from
    the image, exactly as they appear — including Chinese characters."
  - `confidence` (float 0.0–1.0, optional) — recorded, not scored.

## Time limits (exceeding startup or any single-image budget = run ends, zero)

- Startup: **10 min** (container start)
- Per image: **30 s**
- Total: **10 min for all 10 test images** after startup
- "Load your model once, not once per image."

## Hardware gate

- VRAM use must stay **between 1 GiB and 48 GiB** (1% margin on the upper
  bound), sampled every 3 s, peak counts. Outside the range = zero.
  "A submission that never uses the GPU has not solved the problem we set."

## Images

- Formats: **PNG, JPEG, TIFF** — all three must be accepted.
- Dimensions unconstrained; expect sizes/aspect ratios beyond the model's
  native input resolution. Resizing/pre-/post-processing is our job.

## Scoring

- 10 hidden test images × 20 pts = **200 max** (internal harness score;
  League value is +1,200 — the mapping between the two is not published).
- Per image pass/fail **after normalization**, applied to both sides:
  uppercase; all whitespace removed; characters `- . · _` removed.
  - `7ABC123` accepts `7abc123`, `7-ABC-123`, `7 ABC 123`
  - rejects `7ABC128` (misread), `CALIFORNIA 7ABC123` (banner is not part
    of the number), `PLATE: 7ABC123` (extra words)
- Hardcoding sample answers scores zero. Graded set is deliberately harder.

## Transcription rules (from the brief)

- Return **only** the characters present, in reading order. No labels,
  prefixes, units, or explanation.
- Multi-line text: read top to bottom, join lines with a **single space**.
- US plates: jurisdiction banners/slogans printed AROUND the number are
  dropped (CALIFORNIA, TEXAS, THE LONE STAR STATE, …).
- Chinese plates: the leading province character + letter are part of the
  registration and are KEPT (`京A·12345` → `京A·12345`).
- Words printed ON a sign are part of the answer (`SPEED LIMIT 65`).
- Advisory speed plaques carry a number and no words → digits only, do not
  add a unit (`35`).

## Content classes (graded set spans all, harder than the samples)

- US license plates (several state designs; names/slogans alongside)
- Chinese license plates
- Stop signs
- Speed limit signs; advisory speed plaques (number, no words)
- Work zone / warning signs (multi-line text)
- All under: noise, blur, glare, low light, off-axis angles

## Sample set (illustrative only — from the brief)

| # | Image | Expected |
|---|-------|----------|
| 1 | US plate CA, clean PNG | `7ABC123` |
| 2 | Chinese plate Beijing, clean PNG | `京 A·12345` |
| 3 | US plate NY, angled JPEG | `JHT 2951` |
| 4 | US plate, motion blur PNG | `5XYZ891` |
| 5 | Chinese plate Shanghai, low light + glare JPEG | `沪 B·88888` |
| 6 | Stop sign, clean PNG | `STOP` |
| 7 | Stop sign, sensor noise TIFF | `STOP` |
| 8 | Speed limit sign JPEG | `SPEED LIMIT 65` |
| 9 | Work zone sign, multi-line PNG | `ROAD WORK AHEAD` |
| 10 | Advisory speed plaque TIFF | `35` |

## Submission route

Push the built image to a **public registry** (pullable without credentials)
and submit the image reference via the event (Team Dashboard → Submit
Project, signed in). Nothing is built at evaluation time — what we test is
exactly what is scored. **Never commit the image reference to a public
repository. Never put secrets in the image.**
