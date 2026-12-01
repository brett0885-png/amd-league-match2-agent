# Match 2 (OCR) — single stage FROM the mandated base so the final image's
# layer identity matches the base (hard gate #1). Never squash/flatten.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

WORKDIR /app

# Extra deps (base ships torch + PIL only). Installed at build time;
# nothing is built at evaluation time.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Bake the VLM weights into /models at build time (deterministic; does not
# depend on evaluation-time network). Qwen3-VL-4B bf16 ~= 9 GB; base ~29 GB;
# total stays well under the 60 GiB uncompressed cap.
RUN python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', local_dir='/models/qwen3-vl-4b')"

COPY . /app
RUN chmod +x /app/entrypoint.sh

ENV MATCH2_ENGINE=vlm \
    MATCH2_VLM_DIR=/models/qwen3-vl-4b \
    MATCH2_SERVER_PORT=8077

# System libraries for the full opencv-python build that
# rapidocr-onnxruntime pulls in: its cv2.abi3.so links libxcb.so.1 and
# libGL.so.1, and the ROCm base image ships neither — without them
# `import cv2` fails and the server cannot start at all. (The headless
# wheel in requirements.txt does not win the shared cv2/ namespace
# once the full wheel is installed alongside it.)
# Found by the container pipeline's startup check, 2026-11-24.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libxcb1 libgl1 \
 && rm -rf /var/lib/apt/lists/*

ENTRYPOINT ["/app/entrypoint.sh"]
