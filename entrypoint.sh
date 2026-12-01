#!/bin/sh
# Start the resident OCR server (loads the model once), then keep the
# container alive so the harness can exec app.py per image.
set -e
cd /app
python3 -m agent.server &
wait
