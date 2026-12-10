"""Các model bổ trợ kết hợp với VietOCR:
1. Docling Layout Heron (RT-DETR): phân tích bố cục trang (Bảng, Con dấu/Hình, Tiêu đề, Khối chữ).
2. PP-OCRv4 DBNet (ONNX Runtime): phát hiện polygon vùng chữ xoay nghiêng độ chính xác cao.
3. TableGridExtractor: khôi phục cấu trúc lưới ô bảng (hàng x cột) và tách vùng chữ theo từng ô.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyclipper
from PIL import Image
from shapely.geometry import Polygon
# Nạp torch TRƯỚC onnxruntime để các thư viện động cuDNN/cuBLAS của PyTorch sẵn sàng cho onnxruntime-gpu
import torch
import onnxruntime as ort

if hasattr(ort, "set_default_logger_severity"):
    ort.set_default_logger_severity(3)
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:  # noqa: BLE001
        pass

from logger import logger
from preprocess import ink_mask, warp_crop

HERE = Path(__file__).resolve().parent


def resolve_device(requested: str | None = None) -> tuple[str, int | None]:
    """Chuẩn hóa thiết bị chạy model (mặc định ưu tiên GPU 'cuda').
    Trả về (torch_device_str, cuda_device_id_or_None).
    """
    # Giới hạn luồng CPU PyTorch (4-6 luồng) để tránh bão đồng bộ 128-256 luồng OpenMP trên máy chủ A100/EPYC
    cpu_threads = min(6, max(1, int(os.getenv("OMP_NUM_THREADS", "4"))))
    torch.set_num_threads(cpu_threads)

    req = (requested or os.getenv("VIETOCR_DEVICE", "cuda")).strip().lower()
    if req == "cpu":
        return "cpu", None

    if req == "auto" or req.startswith("cuda"):
        if torch.cuda.is_available():
            gpu_id = 0
            if ":" in req:
                try:
                    gpu_id = int(req.split(":", 1)[1])
                except ValueError as exc:
                    raise ValueError(f"Thiết bị CUDA không hợp lệ: {req!r}") from exc
            count = torch.cuda.device_count()
            if gpu_id < 0 or gpu_id >= count:
                raise ValueError(f" Không tìm thấy GPU cuda:{gpu_id} (hệ thống có {count} GPU).")
            # QUAN TRỌNG: PHẢI tắt cudnn.benchmark vì VietOCR có hàng chục chiều rộng ảnh động (W=40..570);
            # bật benchmark khiến cuDNN chạy dò thuật toán vét cạn trên 16 tầng Conv cho MỖI kích thước mới (~1s/bucket -> chậm 40-60s/trang!).
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends.cudnn, "allow_tf32"):
                torch.backends.cudnn.allow_tf32 = True
            dev_str = f"cuda:{gpu_id}" if ":" in req else "cuda"
            return dev_str, gpu_id

        if os.getenv("VIETOCR_STRICT_GPU", "0").strip() == "1":
            raise RuntimeError(
                f"Yêu cầu chạy GPU ({req}) với VIETOCR_STRICT_GPU=1 nhưng torch.cuda.is_available() == False."
            )
        logger.warning(
            f"Đã cấu hình chạy GPU ({req}) nhưng máy hiện tại chưa có CUDA khả dụng; tự động chuyển về CPU."
        )
        return "cpu", None

    return req, None


def find_docling_model_dir(custom_dir: str | Path | None = None) -> Path | None:
    """Tự động tìm thư mục trọng số docling-layout-heron có sẵn trên máy."""
    candidates: list[Path] = []
    if custom_dir:
        candidates.append(Path(custom_dir).expanduser())
    env_dir = os.getenv("VIETOCR_LAYOUT_MODEL")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        HERE / "models" / "docling-layout-heron",
        HERE.parent / "ocr-contour" / "models" / "docling-layout-heron",
        HERE.parent / "ocr-document" / "docling-layout-heron",
    ])
    hf_snaps = sorted(
        Path.home().glob(
            ".cache/huggingface/hub/models--docling-project--docling-layout-heron/snapshots/*"
        )
    )
    candidates.extend(reversed(hf_snaps))
    for path in candidates:
        if (path / "model.safetensors").is_file():
            return path.resolve()
    return None


def find_dbnet_onnx(custom_path: str | Path | None = None) -> str:
    """Tự động tìm ch_PP-OCRv4_det_infer.onnx từ rapidocr_onnxruntime hoặc đường dẫn chỉ định."""
    if custom_path and Path(custom_path).is_file():
        return str(Path(custom_path).resolve())
    env_path = os.getenv("VIETOCR_DBNET_MODEL")
    if env_path and Path(env_path).is_file():
        return str(Path(env_path).resolve())
    try:
        import rapidocr_onnxruntime

        base = os.path.dirname(rapidocr_onnxruntime.__file__)
        hits = glob.glob(os.path.join(base, "**", "*det*.onnx"), recursive=True)
        if hits:
            return sorted(hits)[-1]
    except ImportError:
        pass
    raise FileNotFoundError(
        "Không tìm thấy model DBNet ONNX. Hãy cài 'rapidocr-onnxruntime' hoặc truyền --dbnet-model."
    )


class DoclingLayoutDetector:
    """Phát hiện bố cục trang (Table, Picture/Stamp, Section-header, Text...) bằng Docling Layout Heron."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str = "cuda",
        threads: int = 4,
        thresh: float = 0.38,
    ) -> None:
        resolved_device, _ = resolve_device(device)
        resolved = find_docling_model_dir(model_dir)
        self.available = False
        self.thresh = thresh
        self.predictor = None
        if resolved is None:
            logger.warning("Không tìm thấy trọng số docling-layout-heron; chuyển sang dò bảng hình thái học.")
            return
        try:
            from docling_ibm_models.layoutmodel.layout_predictor import LayoutPredictor

            self.predictor = LayoutPredictor(str(resolved), device=resolved_device, num_threads=threads)
            self.available = True
            logger.info(f"Đã nạp Docling Layout Heron từ {resolved} (device={resolved_device})")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Không thể nạp Docling Layout ({exc}); dùng bộ dò bảng hình thái học.")

    def detect(self, img_bgr: np.ndarray) -> list[dict[str, Any]]:
        if not self.available or self.predictor is None:
            return [{"label": "Table", "score": 1.0, **t} for t in detect_tables_morph(img_bgr)]
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        regions: list[dict[str, Any]] = []
        for d in self.predictor.predict(pil):
            score = float(d["confidence"])
            if score < self.thresh:
                continue
            x, y = max(0, int(d["l"])), max(0, int(d["t"]))
            w, h = max(1, int(d["r"]) - x), max(1, int(d["b"]) - y)
            regions.append({"label": d["label"], "score": score, "bbox": [x, y, w, h]})
        return regions


def detect_tables_morph(
    img_bgr: np.ndarray,
    line_scale: tuple[int, int] = (16, 40),
    min_cell_area: int = 250,
    min_cells: int = 4,
) -> list[dict[str, list[int]]]:
    """Phương án dự phòng không cần model: tìm khung bảng có kẻ viền bằng hình thái học OpenCV."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 19, -8)
    bw = cv2.dilate(bw, np.ones((3, 3), np.uint8))
    horiz = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // line_scale[0]), 1))
    )
    vert = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // line_scale[1])))
    )
    grid = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    tables: list[dict[str, list[int]]] = []
    for idx, node in enumerate(hier[0]):
        if node[3] != -1:
            continue
        cells, child = 0, node[2]
        while child != -1:
            if cv2.contourArea(cnts[child]) > min_cell_area:
                cells += 1
            child = hier[0][child][0]
        if cells >= min_cells:
            tables.append({"bbox": list(cv2.boundingRect(cnts[idx]))})
    tables.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
    return tables


def _contain_ratio(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return (ix * iy) / max(1, min(aw * ah, bw * bh))


def dedupe_tables(tables: list[dict[str, Any]], thr: float = 0.65) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for t in sorted(tables, key=lambda r: -r.get("score", 1.0)):
        if all(_contain_ratio(t["bbox"], k["bbox"]) < thr for k in kept):
            kept.append(t)
    return sorted(kept, key=lambda r: (r["bbox"][1], r["bbox"][0]))


def is_stamp_noise_box(
    box: np.ndarray,
    color_bgr: np.ndarray,
    picture_bboxes: list[list[int]],
) -> bool:
    """Kiểm tra xem một box chữ có phải mảnh chữ cong bên trong con dấu đỏ / quốc huy không.
    Giữ lại hoàn toàn nếu box có mực in màu đen rõ (chữ ký tên hoặc tiêu đề bị đóng dấu đè lên).
    """
    x0, y0 = int(box[:, 0].min()), int(box[:, 1].min())
    x1, y1 = int(box[:, 0].max()), int(box[:, 1].max())
    bbox = [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]
    in_pic = any(_contain_ratio(bbox, p) >= 0.55 for p in picture_bboxes)
    if not in_pic:
        return False

    crop = warp_crop(color_bgr, box)
    if crop.size == 0:
        return True
    b_ch, g_ch, r_ch = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    # Điểm ảnh chữ in đen thật: cả 3 kênh B, G, R đều tối (< 105) và độ lệch màu thấp
    black_ink = (r_ch < 105) & (g_ch < 105) & (b_ch < 105)
    if float(black_ink.mean()) >= 0.025:
        return False
    # Bên trong vùng Picture (con dấu/quốc huy) và chỉ có mực đỏ con dấu hoặc hoa văn vàng -> bỏ
    red_ink = (r_ch - np.maximum(g_ch, b_ch)) > 28
    if float(red_ink.mean()) >= 0.02 or int(crop.min()) > 80:
        return True
    return False


class DBNetTextDetector:
    """Phát hiện vùng chữ xoay nghiêng bằng DBNet (PP-OCRv4 det ONNX)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cuda",
        gpu_id: int | None = 0,
        limit_side: int = 1600,
        thresh: float = 0.32,
        box_thresh: float = 0.45,
        unclip_ratio: float = 1.5,
        max_candidates: int = 1200,
        min_size: int = 3,
    ) -> None:
        onnx_path = find_dbnet_onnx(model_path)
        avail = ort.get_available_providers()
        providers: list[Any] = []
        if device.startswith("cuda") and "CUDAExecutionProvider" in avail:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": int(gpu_id or 0),
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                )
            )
        elif device.startswith("cuda") and "CUDAExecutionProvider" not in avail:
            logger.info(
                "ONNX Runtime hiện chưa có CUDAExecutionProvider (chạy DBNet trên 4 luồng CPU). "
                "Muốn bật GPU cho ONNX: pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu"
            )
        providers.append("CPUExecutionProvider")
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
        sess_opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
        active_provider = self.sess.get_providers()[0]
        self.input_name = self.sess.get_inputs()[0].name
        self.limit_side = limit_side
        self.mean = np.array((0.485, 0.456, 0.406), np.float32).reshape(1, 1, 3)
        self.std = np.array((0.229, 0.224, 0.225), np.float32).reshape(1, 1, 3)
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.max_candidates = max_candidates
        self.min_size = min_size
        logger.info(f"Đã nạp DBNet ONNX từ {onnx_path} (provider={active_provider})")

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
        h, w = img_bgr.shape[:2]
        ratio = min(1.0, self.limit_side / max(h, w, 1))
        nh = max(32, int(round(h * ratio / 32)) * 32)
        nw = max(32, int(round(w * ratio / 32)) * 32)
        resized = cv2.resize(img_bgr, (nw, nh))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - self.mean) / self.std).transpose(2, 0, 1)[None]
        return tensor, (h / nh, w / nw)

    @staticmethod
    def _min_box(contour: np.ndarray) -> tuple[np.ndarray, float]:
        rect = cv2.minAreaRect(contour)
        pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
        left = sorted(pts[:2], key=lambda p: p[1])
        right = sorted(pts[2:], key=lambda p: p[1])
        box = np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)
        return box, float(min(rect[1]))

    @staticmethod
    def _box_score(prob: np.ndarray, contour: np.ndarray) -> float:
        h, w = prob.shape
        pts = contour.reshape(-1, 2)
        x0, x1 = int(np.clip(pts[:, 0].min(), 0, w - 1)), int(np.clip(pts[:, 0].max(), 0, w - 1))
        y0, y1 = int(np.clip(pts[:, 1].min(), 0, h - 1)), int(np.clip(pts[:, 1].max(), 0, h - 1))
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
        cv2.fillPoly(mask, [(pts - [x0, y0]).astype(np.int32)], 1)
        return float(cv2.mean(prob[y0 : y1 + 1, x0 : x1 + 1], mask)[0])

    def _unclip(self, box: np.ndarray) -> np.ndarray | None:
        poly = Polygon(box)
        if poly.length <= 0:
            return None
        dist = poly.area * self.unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        res = offset.Execute(dist)
        return np.array(res[0], dtype=np.float32) if res else None

    def detect(self, img_bgr: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        if img_bgr.size == 0:
            return [], []
        tensor, (sh, sw) = self._preprocess(img_bgr)
        out = self.sess.run(None, {self.input_name: tensor})[0]
        prob = out[0, 0] if out.ndim == 4 else out[0]
        bitmap = (prob > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        h, w = img_bgr.shape[:2]
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        for cnt in contours[: self.max_candidates]:
            pts, sside = self._min_box(cnt)
            if sside < self.min_size:
                continue
            score = self._box_score(prob, cnt)
            if score < self.box_thresh:
                continue
            expanded = self._unclip(pts)
            if expanded is None:
                continue
            box, sside = self._min_box(expanded.reshape(-1, 1, 2))
            if sside < self.min_size + 2:
                continue
            box[:, 0] = np.clip(box[:, 0] * sw, 0, w - 1)
            box[:, 1] = np.clip(box[:, 1] * sh, 0, h - 1)
            boxes.append(box.astype(np.int32))
            scores.append(score)
        return boxes, scores


def extract_table_grid(table_color_bgr: np.ndarray) -> tuple[list[int], list[int], np.ndarray]:
    """Tách đường kẻ ngang/dọc của bảng để khôi phục tọa độ các hàng ys và cột xs.

    Dùng giãn nhẹ (3x3) trước khi mở hình thái học để đường kẻ dọc hơi nghiêng phối cảnh (1-2°)
    ở mép phải bảng rộng không bị đứt.
    """
    th, tw = table_color_bgr.shape[:2]
    gray = cv2.cvtColor(table_color_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(~gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 21, -7)
    bw_d = cv2.dilate(bw, np.ones((3, 3), np.uint8))

    horiz = cv2.morphologyEx(
        bw_d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, tw // 8), 1))
    )
    vert = cv2.morphologyEx(
        bw_d, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(24, th // 12)))
    )

    def find_peaks(proj: np.ndarray, full_len: int, min_ratio: float, min_gap: int) -> list[int]:
        idx = np.where(proj > full_len * 255 * min_ratio)[0]
        if len(idx) == 0:
            return []
        groups = np.split(idx, np.where(np.diff(idx) > min_gap)[0] + 1)
        return [int(round(float(np.mean(g)))) for g in groups if len(g) > 0]

    ys = find_peaks(horiz.sum(axis=1), tw, min_ratio=0.26, min_gap=max(18, th // 32))
    xs = find_peaks(vert.sum(axis=0), th, min_ratio=0.26, min_gap=max(16, tw // 38))

    # Đảm bảo biên ngoài cùng của bảng luôn có mặt nếu đường viền sát rìa bị cắt mất
    if xs and xs[0] > max(35, int(0.08 * tw)):
        xs = [2] + xs
    if xs and tw - xs[-1] > max(45, int(0.08 * tw)):
        xs = xs + [tw - 2]
    if ys and ys[0] > max(35, int(0.10 * th)):
        ys = [2] + ys
    if ys and th - ys[-1] > max(45, int(0.10 * th)):
        ys = ys + [th - 2]

    # Mặt nạ xóa kẻ bảng: chỉ xóa đúng trên nét kẻ thật (bw) + viền mảnh, không ăn lẹm dấu chữ sát mép trên ô
    thin_lines = cv2.dilate((horiz | vert) & bw, np.ones((2, 2), np.uint8))
    return xs, ys, thin_lines


def split_box_by_grid(
    box: np.ndarray,
    xs: list[int],
    ys: list[int],
    min_overhang: int = 8,
) -> list[tuple[int, int, np.ndarray]]:
    """Gán box chữ vào ô (row, col); nếu một box DBNet bắc ngang qua vạch ngăn cột/hàng
    (ví dụ '2' ở cột STT nối liền sang 'NGUYỄN' ở cột Tên thành viên), tự cắt box theo vạch ngăn ô.
    """
    nr, nc = len(ys) - 1, len(xs) - 1
    if nr <= 0 or nc <= 0:
        return []
    bx0, by0 = int(box[:, 0].min()), int(box[:, 1].min())
    bx1, by1 = int(box[:, 0].max()), int(box[:, 1].max())
    cy = 0.5 * (by0 + by1)

    ri = next((r for r in range(nr) if ys[r] - 6 <= cy <= ys[r + 1] + 6), None)
    if ri is None:
        return []

    # Tìm mọi cột mà đoạn [bx0, bx1] đè lên đáng kể
    spanned_cols = [
        c
        for c in range(nc)
        if min(bx1, xs[c + 1]) - max(bx0, xs[c]) >= min_overhang
    ]
    if not spanned_cols:
        cx = 0.5 * (bx0 + bx1)
        ci = next((c for c in range(nc) if xs[c] - 6 <= cx <= xs[c + 1] + 6), None)
        return [(ri, ci, box)] if ci is not None else []

    if len(spanned_cols) == 1:
        return [(ri, spanned_cols[0], box)]

    # Box tràn qua nhiều cột -> cắt thành từng box con nằm gọn trong từng cột
    pieces: list[tuple[int, int, np.ndarray]] = []
    for ci in spanned_cols:
        cx0 = max(bx0, xs[ci] + 2)
        cx1 = min(bx1, xs[ci + 1] - 2)
        cy0 = max(by0, ys[ri] + 2)
        cy1 = min(by1, ys[ri + 1] - 2)
        if cx1 - cx0 >= 6 and cy1 - cy0 >= 8:
            sub_box = np.array(
                [[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]], dtype=np.int32
            )
            pieces.append((ri, ci, sub_box))
    return pieces


def collect_table_cells_crops(
    table_color_bgr: np.ndarray,
    table_clean_bgr: np.ndarray,
    detector: DBNetTextDetector,
) -> tuple[int, int, list[tuple[int, int, float, float, np.ndarray]]]:
    """Trích các mảnh ảnh dòng chữ theo từng ô (row, col) của bảng.
    Trả về (nrows, ncols, [(row, col, order_y, order_x, crop_clean_bgr), ...]).
    """
    xs, ys, grid_mask = extract_table_grid(table_color_bgr)
    clean_no_lines = table_clean_bgr.copy()
    paper_bg = (
        np.percentile(table_clean_bgr.reshape(-1, 3), 80, axis=0).astype(np.uint8)
        if table_clean_bgr.ndim == 3 and table_clean_bgr.size > 0
        else 255
    )
    clean_no_lines[grid_mask > 0] = paper_bg

    tboxes, _ = detector.detect(clean_no_lines)
    if len(xs) < 2 or len(ys) < 2:
        # Bảng không có đường kẻ lưới rõ -> sắp xếp theo hàng y và cột x của các box DBNet
        items: list[tuple[int, int, float, float, np.ndarray]] = []
        for idx, b in enumerate(tboxes):
            crop = warp_crop(clean_no_lines, b)
            if (ink_mask(crop) > 0).sum() >= 12:
                items.append((0, idx, float(b[:, 1].min()), float(b[:, 0].min()), crop))
        return (1 if items else 0), len(items), items

    nr, nc = len(ys) - 1, len(xs) - 1
    has_box = [[False] * nc for _ in range(nr)]
    cell_crops: list[tuple[int, int, float, float, np.ndarray]] = []

    for b in tboxes:
        for ri, ci, sub_b in split_box_by_grid(b, xs, ys):
            crop = warp_crop(clean_no_lines, sub_b)
            if (ink_mask(crop) > 0).sum() >= 10:
                has_box[ri][ci] = True
                cell_crops.append(
                    (ri, ci, float(sub_b[:, 1].min()), float(sub_b[:, 0].min()), crop)
                )

    # Quét bù các ô nhỏ chỉ có 1 ký tự (như cột STT: 1, 2, 3) mà DBNet có thể bỏ sót
    th, tw = clean_no_lines.shape[:2]
    for ri in range(nr):
        for ci in range(nc):
            if has_box[ri][ci]:
                continue
            y0, y1 = max(0, ys[ri] + 4), min(th, ys[ri + 1] - 4)
            x0, x1 = max(0, xs[ci] + 4), min(tw, xs[ci + 1] - 4)
            if y1 - y0 < 10 or x1 - x0 < 6:
                continue
            cell_img = clean_no_lines[y0:y1, x0:x1]
            if (ink_mask(cell_img) > 0).sum() >= 12:
                cell_crops.append((ri, ci, float(y0), float(x0), cell_img))

    return nr, nc, cell_crops
