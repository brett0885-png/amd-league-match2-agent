#!/usr/bin/env python3
"""Match 2 contract entry point.

Invocation (harness):  python3 /app/app.py --input-image /app/input/image_01.png
Output:                /app/output/<input-name>_output.json
                       {"text": "...", "confidence": 0.0-1.0}

Strategy: ask the resident server first (engine already loaded, fast).
If the server is unreachable, fall back to an in-process RapidOCR read so a
valid JSON is ALWAYS written — one bad image must never zero the whole run.
This script never raises: on total failure it writes an empty text.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SERVER = "http://127.0.0.1:{}/ocr".format(os.environ.get("MATCH2_SERVER_PORT", "8077"))
HEALTH = "http://127.0.0.1:{}/health".format(os.environ.get("MATCH2_SERVER_PORT", "8077"))
OUTPUT_DIR = Path(os.environ.get("MATCH2_OUTPUT_DIR", "/app/output"))


def via_server(image_path: str, wait_s: float = 15.0):
    """Wait briefly for the resident server, then ask it to read the image."""
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH, timeout=2) as resp:
                if json.loads(resp.read()).get("ok"):
                    break
        except Exception:
            time.sleep(0.5)
    else:
        return None
    req = urllib.request.Request(
        SERVER,
        data=json.dumps({"path": image_path}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        out = json.loads(resp.read())
    if not out.get("ok"):
        return None
    return out["text"], float(out.get("confidence", 0.0))


def via_fallback(image_path: str):
    from agent.ocr_engine import RapidOCRBackend
    from agent.pipeline import run_on_image

    text, conf, _ = run_on_image(RapidOCRBackend(), image_path)
    return text, conf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True)
    args = parser.parse_args()

    text, conf = "", 0.0
    try:
        got = via_server(args.input_image)
        if got is None:
            got = via_fallback(args.input_image)
        text, conf = got
    except Exception:
        try:
            text, conf = via_fallback(args.input_image)
        except Exception:
            text, conf = "", 0.0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{Path(args.input_image).stem}_output.json"
    out_path.write_text(json.dumps({"text": text, "confidence": round(conf, 4)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
