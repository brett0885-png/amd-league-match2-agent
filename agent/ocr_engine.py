"""OCR engines. Both return lines: list of (y_top, text, confidence).

- RapidOCRBackend: PaddleOCR models via ONNX Runtime. CPU-fast, strong on
  Chinese plates, no GPU needed. This is the local engine and the in-container
  fallback that guarantees an answer inside the 30 s/image budget.
- QwenVLMBackend: Qwen3-VL via transformers on ROCm torch. The container's
  primary engine (a competitor's Qwen3-VL entry is validated on this exact
  harness: 0.2-0.4 s/image, ~18 GiB peak on MI300X). GPU-only; imported
  lazily so this module loads fine on a CPU box.
"""

import os

import numpy as np

VLM_PROMPT = (
    "Transcribe ALL text visible in this image exactly as it appears, "
    "in reading order, top to bottom. Output only the text, one line per "
    "line of text in the image. Do not add labels, explanations or units."
)


class RapidOCRBackend:
    name = "rapidocr"

    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def read(self, img_bgr: np.ndarray):
        result, _ = self._engine(img_bgr)
        if not result:
            return []
        lines = []
        for box, text, conf in result:
            y_top = min(pt[1] for pt in box)
            lines.append((float(y_top), str(text), float(conf)))
        return lines


class QwenVLMBackend:
    name = "qwen3-vl"

    def __init__(self, model_id: str | None = None, model_dir: str | None = None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        source = model_dir or model_id or os.environ.get(
            "MATCH2_VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct"
        )
        self._torch = torch
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            source, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        self._processor = AutoProcessor.from_pretrained(source)

    def read(self, img_bgr: np.ndarray):
        import cv2
        from qwen_vl_utils import process_vision_info

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image

        pil = Image.fromarray(rgb)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": VLM_PROMPT},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to("cuda")
        with self._torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=128)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        lines = [
            (float(idx), line.strip(), 0.9)
            for idx, line in enumerate(decoded.splitlines())
            if line.strip()
        ]
        return lines


def make_engine(kind: str | None = None):
    kind = (kind or os.environ.get("MATCH2_ENGINE", "rapid")).lower()
    if kind in ("vlm", "qwen", "qwen3-vl"):
        return QwenVLMBackend(model_dir=os.environ.get("MATCH2_VLM_DIR") or None)
    return RapidOCRBackend()
