"""Đọc file ảnh hoặc render từng trang PDF bằng PyMuPDF trong giới hạn kích thước an toàn."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

PDF_DPI = int(os.getenv("PDF_DPI", "220"))
MAX_PREPROCESS_PIXELS = int(os.getenv("MAX_PREPROCESS_PIXELS", "40000000"))
SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def parse_page_spec(spec: str) -> set[int] | None:
    """Chuỗi trang dạng '1,3,5-7' -> tập số trang (1-indexed); rỗng -> None (lấy hết)."""
    spec = (spec or "").strip()
    if not spec:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        else:
            pages.add(int(part))
    return pages or None


def iter_pdf_images(
    pdf_path: str | Path,
    dpi: int = PDF_DPI,
    max_pixels: int = MAX_PREPROCESS_PIXELS,
    selected_pages: set[int] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Render lần lượt các trang PDF sang ảnh BGR."""
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("dpi phải là số hữu hạn lớn hơn 0.")
    if not isinstance(max_pixels, int) or max_pixels <= 0:
        raise ValueError("max_pixels phải là số nguyên dương.")
    import pymupdf

    with pymupdf.open(str(pdf_path)) as document:
        if not document.is_pdf:
            raise ValueError(f"File không phải PDF: {pdf_path}")
        if document.needs_pass:
            raise ValueError("PDF có mật khẩu. Hãy mở khóa PDF trước khi xử lý.")
        for page_number, page in enumerate(document, 1):
            if selected_pages is not None and page_number not in selected_pages:
                continue
            rect = page.rect
            if rect.is_empty or rect.width <= 0 or rect.height <= 0:
                raise ValueError(f"Trang PDF {page_number} có kích thước không hợp lệ.")
            px_w = max(1, math.ceil(rect.width * dpi / 72))
            px_h = max(1, math.ceil(rect.height * dpi / 72))
            if px_w * px_h <= max_pixels:
                zoom = dpi / 72
                matrix = pymupdf.Matrix(zoom, zoom)
                width, height = px_w, px_h
            else:
                scale = math.sqrt(max_pixels / (px_w * px_h))
                width = min(max_pixels, max(1, int(px_w * scale)))
                height = min(max_pixels // width, max(1, int(px_h * scale)))
                matrix = pymupdf.Matrix(width / rect.width, height / rect.height)
            pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
            image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if image.shape[0] * image.shape[1] > max_pixels:
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            yield page_number, image


def iter_images(
    source: str | Path,
    dpi: int = PDF_DPI,
    selected_pages: set[int] | None = None,
) -> Iterator[tuple[str, np.ndarray]]:
    """Đọc một file ảnh hoặc render lần lượt từng trang PDF -> (tên_trang, ảnh_BGR)."""
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file ảnh/PDF: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Định dạng không hỗ trợ: {path.suffix} ({path})")
    if path.suffix.lower() == ".pdf":
        for page_idx, image in iter_pdf_images(path, dpi=dpi, selected_pages=selected_pages):
            yield f"{path.stem}_page_{page_idx:02d}", image
        return
    arr = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không thể đọc ảnh: {path}")
    yield path.stem, image
