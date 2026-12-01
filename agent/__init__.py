"""Match 2 (OCR) agent package.

Pipeline: preprocess variants -> OCR engine (VLM on GPU in the container,
RapidOCR on CPU as fallback / local engine) -> brief-rule post-processing.
"""
