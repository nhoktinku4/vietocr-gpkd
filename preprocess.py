"""Tiền xử lý ảnh giấy phép kinh doanh trước khi phát hiện vùng chữ và đưa vào VietOCR."""

from __future__ import annotations

import os

import cv2
import numpy as np

# Giới hạn số luồng OpenCV để tránh tranh chấp 64-256 luồng OpenMP trên máy chủ GPU lớn
cv2.setNumThreads(min(4, os.cpu_count() or 4))

MIN_LONG_SIDE = 1800
MAX_LONG_SIDE = 2200


def upscale(
    img_bgr: np.ndarray,
    min_long: int = MIN_LONG_SIDE,
    max_long: int = MAX_LONG_SIDE,
) -> np.ndarray:
    """Chuẩn hóa kích thước trang về khoảng [min_long, max_long] để chữ đủ nét mà không dư pixel ở PDF 300 DPI."""
    h, w = img_bgr.shape[:2]
    long_side = max(h, w, 1)
    if long_side < min_long * 0.95:
        factor = min_long / long_side
        return cv2.resize(img_bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    if long_side > max_long * 1.08:
        factor = max_long / long_side
        return cv2.resize(img_bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return img_bgr


def sharpen(img_bgr: np.ndarray, amount: float = 0.35) -> np.ndarray:
    if amount <= 0:
        return img_bgr
    blur = cv2.GaussianBlur(img_bgr, (0, 0), 1.1)
    return cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)


def clean_background(img_bgr: np.ndarray, sharpen_amount: float = 0.0) -> np.ndarray:
    """Khử nền hoa văn màu (vàng/hồng/quốc huy chìm) và cân bằng bóng tối ảnh chụp điện thoại.

    - max(B, G, R): nền hoa văn vàng/đỏ nhạt sáng ở kênh R/G nên chuyển thành trắng,
      trong khi chữ in đen tối ở cả 3 kênh nên giữ nguyên độ đậm.
    - Chia cho nền ước lượng (morphological closing + blur) để làm phẳng vùng bóng râm.
    - Kéo tương phản mượt (không nhị phân hóa gắt) để giữ nguyên dấu tiếng Việt mảnh.
    """
    g = img_bgr.max(axis=2)
    h, w = g.shape[:2]
    # Ước lượng nền sáng tần số thấp trên ảnh thu nhỏ 1/4 giúp tăng tốc ~15x mà giữ nguyên chất lượng
    small = cv2.resize(g, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    ks = max(9, (min(small.shape[:2]) // 28) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (ks, ks), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(g, bg, scale=255)
    lo = float(np.percentile(norm, 0.5))
    stretched = (norm.astype(np.float32) - lo) * 255.0 / max(1.0, 240.0 - lo)
    gray = np.clip(stretched, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return sharpen(bgr, sharpen_amount)


def estimate_skew(clean_bgr: np.ndarray, max_deg: float = 7.0, step: float = 0.25) -> float:
    """Ước lượng góc nghiêng trang trên ảnh đã khử nền/bóng tối."""
    g = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY) if clean_bgr.ndim == 3 else clean_bgr
    scale = 1000.0 / max(g.shape[:2])
    if scale < 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = bw.shape
    # Bỏ sát viền ảnh (hay có cạnh bàn chụp điện thoại làm lệch góc xoay)
    mx, my = int(0.06 * w), int(0.06 * h)
    if h - 2 * my > 100 and w - 2 * mx > 100:
        bw_crop = bw[my : h - my, mx : w - mx]
    else:
        bw_crop = bw
    ch, cw = bw_crop.shape
    best_score, best_angle = -1.0, 0.0
    for angle in np.arange(-max_deg, max_deg + step * 0.5, step):
        mat = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), float(angle), 1.0)
        rot = cv2.warpAffine(bw_crop, mat, (cw, ch), flags=cv2.INTER_NEAREST)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        score = float(np.square(np.diff(row_sums)).sum())
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def deskew_pair(
    color_bgr: np.ndarray,
    clean_bgr: np.ndarray,
    min_deg: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Xoay thẳng đồng thời ảnh màu gốc và ảnh đã làm sạch theo cùng một góc."""
    angle = estimate_skew(clean_bgr)
    if abs(angle) < min_deg:
        return color_bgr, clean_bgr, 0.0
    h, w = color_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot_color = cv2.warpAffine(
        color_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    rot_clean = cv2.warpAffine(
        clean_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rot_color, rot_clean, angle


def prepare_page(
    raw_bgr: np.ndarray,
    min_long: int = MIN_LONG_SIDE,
    do_deskew: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chuẩn bị 1 trang: phóng to -> khử hoa văn/bóng tối -> xoay thẳng.
    Trả về (color_upright, clean_upright, skew_angle).
    """
    up_color = upscale(raw_bgr, min_long=min_long)
    up_clean = clean_background(up_color)
    if not do_deskew:
        return up_color, up_clean, 0.0
    return deskew_pair(up_color, up_clean)


def warp_crop(img_bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Cắt phối cảnh từ polygon 4 đỉnh [tl, tr, br, bl] thành dải chữ nằm ngang."""
    pts = box.astype(np.float32)
    w = int(round(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]))))
    h = int(round(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]))))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        img_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    # Chỉ xoay nếu thực sự là dòng chữ dựng dọc (không xoay nhầm chữ số '1' hẹp cao ~30x16)
    if h / max(w, 1) >= 3.5 and h >= 80:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def ink_mask(crop_bgr: np.ndarray, min_contrast: int = 32, max_dark_min: int = 198) -> np.ndarray:
    """Mặt nạ nhị phân các nét mực thật (dùng kênh max(B,G,R) để hoạt động chính xác trên cả ảnh đã
    khử nền lẫn ảnh màu gốc khi chạy --no-preprocess), loại bỏ chấm bụi < 5px.
    """
    g = crop_bgr.max(axis=2) if crop_bgr.ndim == 3 else crop_bgr
    if g.size == 0:
        return np.zeros_like(g)
    if int(g.max()) - int(g.min()) < min_contrast or int(g.min()) > max_dark_min:
        return np.zeros_like(g)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    cleaned = np.zeros_like(bw)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= 5:
            cleaned[labels == idx] = 255
    return cleaned
