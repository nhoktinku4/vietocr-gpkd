"""HTTP API (FastAPI): POST /ocr nhận 1 hoặc nhiều file ảnh/PDF của một GPKD -> trả JSON trích xuất.

Chạy:
    uvicorn api:app --host 0.0.0.0 --port 8002
Gọi:
    curl -F "files=@data/image.png" http://localhost:8002/ocr
    curl -F "files=@data/IMG_0736.jpg" -F "files=@data/IMG_0738.jpg" http://localhost:8002/ocr
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import shutil
import tempfile
import time

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
import torch

from extractor import load_templates
from image_io import SUPPORTED_SUFFIXES
from logger import logger, request_id_context
from main import run_flow
from vietocr_engine import VietOCREngine

app = FastAPI(title="VietOCR GPKD")


@lru_cache(maxsize=1)
def _resources():
    return VietOCREngine(), load_templates()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


@app.post("/ocr")
def ocr(
    file: UploadFile | None = File(None, description="Một file ảnh hoặc PDF (tương thích client cũ)"),
    files: list[UploadFile] | None = File(None, description="Một hoặc nhiều ảnh là các trang của cùng 1 GPKD"),
    include_text: bool = Query(False, description="Trả kèm văn bản OCR thô (text.txt)"),
    preprocess: bool | None = Query(
        None,
        description="Bật/tắt bước tiền xử lý ảnh (true/false); mặc định theo cấu hình VIETOCR_PREPROCESS của server",
    ),
):
    uploads = list(files or [])
    if file is not None:
        uploads.insert(0, file)
    if not uploads:
        raise HTTPException(400, "Cần gửi ít nhất một file qua trường 'file' hoặc 'files'.")

    for up in uploads:
        suffix = Path(up.filename or "").suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                400,
                f"Định dạng không hỗ trợ: {suffix or '(không có đuôi)'}; chấp nhận {sorted(SUPPORTED_SUFFIXES)}",
            )

    engine, templates = _resources()
    started = time.perf_counter()
    first_name = Path(uploads[0].filename or "upload").name
    req_token = request_id_context.set(first_name)

    try:
        with tempfile.TemporaryDirectory(prefix="vietocr_gpkd_") as tmp:
            tmp_path = Path(tmp)
            saved_paths: list[Path] = []
            for idx, up in enumerate(uploads, 1):
                safe_name = Path(up.filename or f"page_{idx}.png").name
                dst = tmp_path / f"{idx:02d}_{safe_name}"
                with dst.open("wb") as f:
                    shutil.copyfileobj(up.file, f)
                saved_paths.append(dst)

            logger.info(
                f"API nhận {len(saved_paths)} file ({', '.join(p.name for p in saved_paths)}, model={engine.model_name})"
            )
            try:
                result = run_flow(
                    saved_paths if len(saved_paths) > 1 else saved_paths[0],
                    tmp_path / "out",
                    engine,
                    templates,
                    save_debug=False,
                    use_preprocess=preprocess,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(500, f"Xử lý OCR thất bại: {exc}") from exc

        elapsed = round(time.perf_counter() - started, 2)
    finally:
        request_id_context.reset(req_token)

    body = {
        "filename": ", ".join(up.filename or "" for up in uploads),
        "pages": result["pages"],
        "seconds": elapsed,
        "model": engine.model_name,
        "device": engine.device,
        "extracted": result["extracted"],
    }
    if include_text:
        body["text"] = result["text"]
    return body
