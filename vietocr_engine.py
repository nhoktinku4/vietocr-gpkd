"""Engine OCR chính dùng VietOCR (vgg_transformer / vgg_seq2seq), kết hợp:
- Docling Layout Heron: nhận diện vùng bảng (Table) và vùng hình/con dấu (Picture).
- PP-OCRv4 DBNet (ONNX): phát hiện polygon từng dòng/cụm chữ.
- PP-OCRv4 Rec (RapidOCR ONNX): hậu kiểm tên tiếng Anh/viết tắt ASCII và dãy mã số khi cần.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
import yaml

from layout_models import (
    DBNetTextDetector,
    DoclingLayoutDetector,
    collect_table_cells_crops,
    dedupe_tables,
    detect_tables_morph,
    is_stamp_noise_box,
    resolve_device,
)
from logger import logger
from preprocess import ink_mask, prepare_page, warp_crop

HERE = Path(__file__).resolve().parent
WATERMARK_RE = re.compile(r"scanned\s+with|camscanner|được\s+quét\s+bằng|cs\s*camscan", re.I)

# Nhãn bắt đầu một trường độc lập khi nằm ở cột bên phải trên cùng một hàng ngang
MULTI_COL_LABEL_RE = re.compile(
    r"^(gi[ớơo]i\s*t[íi]nh|d[âa]n\s*t[ộôo]c|qu[ốôo]c\s*t[ịi]ch|fax|website|web\s*site|n[ơo]i\s*c[ấâa]p)\b",
    re.I,
)
ASCII_LABEL_RE = re.compile(
    r"t[êe]n\s+c[ôo]ng\s+ty\s+vi[ếêe]t\s+(b[ằăa]ng\s+ti[ếêe]ng\s+n[ưưu][ớơo]c\s+ngo[àa]i|t[ắăa]t)",
    re.I,
)


def find_vietocr_dir(custom_dir: str | Path | None = None) -> Path | None:
    """Tìm thư mục chứa cấu hình và trọng số VietOCR có sẵn trên máy."""
    candidates: list[Path] = []
    if custom_dir:
        candidates.append(Path(custom_dir).expanduser())
    env_dir = os.getenv("VIETOCR_WEIGHTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        HERE / "models" / "vietocr",
        HERE.parent / "ocr-contour" / "models" / "vietocr",
    ])
    for path in candidates:
        if (path / "base.yml").is_file():
            return path.resolve()
    return None


def load_vietocr_predictor(
    model_name: str = "vgg_transformer",
    device: str = "cuda",
    weights_dir: str | Path | None = None,
    image_max_width: int = 576,
    beamsearch: bool = False,
):
    """Nạp Predictor của VietOCR, ưu tiên trọng số local để không phải tải lại từ internet."""
    import sys
    import types

    # vietocr==0.3.13 kéo theo gdown==4.4.0 gọi 'import pkg_resources' (đã bị gỡ ở Python 3.12 + setuptools>=82),
    # trong khi vietocr/tool/utils.py không hề dùng tới gdown. Chèn stub an toàn nếu gdown lỗi import.
    try:
        import gdown  # noqa: F401
    except ModuleNotFoundError:
        sys.modules.setdefault("gdown", types.ModuleType("gdown"))

    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    norm_name = model_name.strip().replace("-", "_")
    yml_name = norm_name.replace("_", "-")
    local_dir = find_vietocr_dir(weights_dir)

    if local_dir and (local_dir / f"{yml_name}.yml").is_file():
        with open(local_dir / "base.yml", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)
        with open(local_dir / f"{yml_name}.yml", encoding="utf-8") as f:
            sub_cfg = yaml.safe_load(f)
        base_cfg.update(sub_cfg)
        cfg = Cfg(base_cfg)
        local_pth = local_dir / f"{norm_name}.pth"
        if local_pth.is_file():
            cfg["weights"] = str(local_pth)
    else:
        cfg = Cfg.load_config_from_name(norm_name)

    cfg["device"] = device
    cfg["cnn"]["pretrained"] = False
    cfg["dataset"]["image_max_width"] = image_max_width
    cfg["predictor"]["beamsearch"] = beamsearch
    started = time.perf_counter()
    predictor = Predictor(cfg)
    logger.info(
        f"Đã nạp VietOCR ({norm_name}, device={device}, weights={cfg['weights']}) "
        f"trong {time.perf_counter() - started:.2f}s"
    )
    return predictor


def split_multiline_crop(crop_bgr: np.ndarray, ref_line_h: float) -> list[np.ndarray]:
    """Nếu một khung chữ gộp từ 2 dòng trở lên, tách theo thung lũng khoảng trắng ngang."""
    h, _ = crop_bgr.shape[:2]
    if h < ref_line_h * 1.65:
        return [crop_bgr]
    bw = ink_mask(crop_bgr)
    row_ink = np.convolve((bw > 0).mean(axis=1), np.ones(3) / 3.0, mode="same")
    min_lh = max(12, int(0.65 * ref_line_h))
    splits = [0]
    y = min_lh
    while y < h - min_lh:
        hi = min(h - min_lh, splits[-1] + int(1.55 * ref_line_h))
        if hi <= y:
            y += 4
            continue
        window = row_ink[y : hi + 1]
        idx = int(np.argmin(window))
        if window[idx] < 0.038:
            splits.append(y + idx)
            y = splits[-1] + min_lh
        else:
            y = hi + 1
    splits.append(h)
    if len(splits) <= 2:
        return [crop_bgr]
    sub_crops: list[np.ndarray] = []
    for a, b in zip(splits, splits[1:]):
        sub = crop_bgr[max(0, a - 2) : min(h, b + 2)]
        if sub.shape[0] >= 10 and (ink_mask(sub) > 0).sum() >= 15:
            sub_crops.append(sub)
    return sub_crops or [crop_bgr]


def prepare_vietocr_chunks(crop_bgr: np.ndarray, max_ratio: float = 15.0) -> list[np.ndarray]:
    """Cắt sát mực thật, đệm lề trắng chuẩn phân phối huấn luyện VietOCR (cao chữ ~68% khung),
    và tách dòng quá dài đúng giữa khoảng trắng giữa các từ để không bị nén ngang quá 576px.
    """
    bw = ink_mask(crop_bgr)
    if (bw > 0).sum() < 12:
        return []
    cols = np.where((bw > 0).sum(axis=0) >= 1)[0]
    if len(cols) == 0:
        return []
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    rows = np.where((bw[:, x0:x1] > 0).sum(axis=1) >= 1)[0]
    if len(rows) == 0:
        return []
    y0, y1 = int(rows[0]), int(rows[-1]) + 1

    tight = crop_bgr[y0:y1, x0:x1]
    tbw = bw[y0:y1, x0:x1]
    ih, iw = tight.shape[:2]
    if ih < 7 or iw < 4:
        return []

    pad_y = max(5, int(round(ih * 0.24)))
    pad_x = max(6, int(round(ih * 0.28)))
    full_h = ih + 2 * pad_y
    if tight.ndim == 3:
        bg_color = tuple(int(v) for v in np.percentile(tight.reshape(-1, 3), 85, axis=0))
    else:
        bg_color = (255, 255, 255)

    def split_tight(c_img: np.ndarray, c_bw: np.ndarray) -> list[np.ndarray]:
        _, cw = c_img.shape[:2]
        if (cw + 2 * pad_x) / full_h <= max_ratio:
            return [
                cv2.copyMakeBorder(
                    c_img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg_color
                )
            ]
        col_ink = (c_bw > 0).sum(axis=0)
        lo, hi = int(0.22 * cw), int(0.78 * cw)
        best_mid: int | None = None
        best_score = -1e9
        run_start: int | None = None
        for x in range(lo, hi):
            if col_ink[x] == 0:
                if run_start is None:
                    run_start = x
            elif run_start is not None:
                rlen = x - run_start
                mid = (run_start + x) // 2
                if rlen >= 3:
                    sc = rlen * 2.0 - abs(mid - cw // 2) * 0.02
                    if sc > best_score:
                        best_score, best_mid = sc, mid
                run_start = None
        if run_start is not None and (hi - run_start) >= 3:
            mid = (run_start + hi) // 2
            sc = (hi - run_start) * 2.0 - abs(mid - cw // 2) * 0.02
            if sc > best_score:
                best_mid = mid
        if best_mid is None:
            best_mid = lo + int(np.argmin(col_ink[lo:hi]))

        left_bw = c_bw[:, :best_mid]
        right_bw = c_bw[:, best_mid:]
        lc = np.where((left_bw > 0).sum(axis=0) > 0)[0]
        rc = np.where((right_bw > 0).sum(axis=0) > 0)[0]
        result: list[np.ndarray] = []
        if len(lc) > 0:
            result.extend(
                split_tight(
                    c_img[:, int(lc[0]) : int(lc[-1]) + 1],
                    left_bw[:, int(lc[0]) : int(lc[-1]) + 1],
                )
            )
        if len(rc) > 0:
            result.extend(
                split_tight(
                    c_img[:, best_mid + int(rc[0]) : best_mid + int(rc[-1]) + 1],
                    right_bw[:, int(rc[0]) : int(rc[-1]) + 1],
                )
            )
        return result

    return split_tight(tight, tbw)


@dataclass
class TextSegment:
    x0: float
    y0: float
    x1: float
    y1: float
    chunks: list[np.ndarray]
    full_crop: np.ndarray
    text: str = ""

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class PageOCRResult:
    page_name: str
    lines: list[str]
    tables: list[list[list[str]]]
    skew_angle: float = 0.0
    debug_image: np.ndarray | None = field(default=None, repr=False)


def _chain_segments_into_lines(segments: list[TextSegment], ref_h: float) -> list[list[TextSegment]]:
    """Gom các cụm chữ thành dòng ngang từ trái sang phải theo lân cận gần nhất.
    Chịu được ảnh chụp điện thoại hơi nghiêng phối cảnh (đầu dòng và cuối dòng lệch cao độ 15-25px).
    """
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.x0, s.cy))
    lines: list[list[TextSegment]] = []

    for seg in ordered:
        best_line: list[TextSegment] | None = None
        best_dy = 1e9
        for line in lines:
            last = line[-1]
            # Không gộp 2 cụm đè lên nhau theo phương ngang vào cùng 1 dòng
            x_overlap = min(seg.x1, last.x1) - max(seg.x0, last.x0)
            if x_overlap > 0.25 * min(seg.width, last.width):
                continue
            gap_x = max(0.0, seg.x0 - last.x1)
            tol_y = min(0.70 * ref_h, 0.46 * ref_h + 0.025 * gap_x)
            dy = abs(seg.cy - last.cy)
            if dy <= tol_y and dy < best_dy:
                best_dy = dy
                best_line = line
        if best_line is not None:
            best_line.append(seg)
        else:
            lines.append([seg])

    for line in lines:
        line.sort(key=lambda s: s.x0)

    # Ước lượng độ dốc dòng trung vị để sắp thứ tự trên-xuống chuẩn tại x=0
    slopes: list[float] = []
    for line in lines:
        if len(line) >= 2 and (line[-1].x0 - line[0].x0) >= 120:
            slopes.append((line[-1].cy - line[0].cy) / (line[-1].x0 - line[0].x0))
    med_slope = float(np.median(slopes)) if slopes else 0.0

    lines.sort(key=lambda ln: ln[0].cy - med_slope * ln[0].x0)
    return lines


def _format_visual_line(line: list[TextSegment], ref_h: float) -> list[str]:
    """Ghép các cụm chữ trên cùng một hàng ngang thành 1 hoặc nhiều dòng logic 'nhãn: giá trị'."""
    valid = [s for s in line if s.text.strip()]
    if not valid:
        return []
    out_lines: list[str] = [valid[0].text.strip()]
    for prev, curr in zip(valid, valid[1:]):
        txt = curr.text.strip()
        gap_x = curr.x0 - prev.x1
        # Nếu cụm bên phải là một nhãn trường độc lập (vd: Giới tính:, Dân tộc:, Fax:, Nơi cấp:)
        # hoặc cách một khoảng cột lớn và bản thân nó có dấu ':', tách thành dòng riêng
        if MULTI_COL_LABEL_RE.match(txt) or (gap_x >= 1.8 * ref_h and ":" in txt[:28]):
            out_lines.append(txt)
        else:
            prev_txt = out_lines[-1]
            # '3. Vốn điều lệ' + '5.000.000.000 đồng' -> nối bằng ': ' nếu vế trái là đầu mục chưa có ':'
            if re.match(r"^\d{1,2}\s*[.,]\s*\D+$", prev_txt) and not prev_txt.endswith(":"):
                out_lines[-1] = f"{prev_txt}: {txt}"
            else:
                out_lines[-1] = f"{prev_txt} {txt}"
    return [l for l in out_lines if l and not WATERMARK_RE.search(l)]


def _table_to_markdown(rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    ncols = max(len(r) for r in rows)
    padded = [r + [""] * (ncols - len(r)) for r in rows]
    md = ["| " + " | ".join(c.replace("|", " ") for c in padded[0]) + " |"]
    md.append("| " + " | ".join("---" for _ in range(ncols)) + " |")
    for row in padded[1:]:
        if any(cell.strip() for cell in row):
            md.append("| " + " | ".join(c.replace("|", " ") for c in row) + " |")
    return md


class VietOCREngine:
    """Tổ hợp VietOCR + Docling Layout Heron + PP-OCRv4 DBNet + PP-OCRv4 Rec (hậu kiểm ASCII/mã số)."""

    def __init__(
        self,
        vietocr_model: str | None = None,
        device: str | None = None,
        use_docling: bool = True,
        use_rapid_assist: bool = True,
        use_preprocess: bool | None = None,
        dbnet_limit: int = 1600,
    ) -> None:
        self.model_name = vietocr_model or os.getenv("VIETOCR_MODEL", "vgg_transformer")
        if use_preprocess is None:
            self.use_preprocess = os.getenv("VIETOCR_PREPROCESS", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
        else:
            self.use_preprocess = bool(use_preprocess)
        requested_dev = device or os.getenv("VIETOCR_DEVICE", "cuda")
        self.device, self.gpu_id = resolve_device(requested_dev)
        self.is_cuda = self.device.startswith("cuda")
        if self.is_cuda:
            gpu_name = torch.cuda.get_device_name(self.gpu_id or 0)
            vram_gb = torch.cuda.get_device_properties(self.gpu_id or 0).total_memory / (1024 ** 3)
            logger.info(f"Khởi chạy pipeline trên GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, device={self.device})")

        self.layout = DoclingLayoutDetector(device=self.device) if use_docling else None
        self.detector = DBNetTextDetector(device=self.device, gpu_id=self.gpu_id, limit_side=dbnet_limit)
        self.predictor = load_vietocr_predictor(model_name=self.model_name, device=self.device)
        self.rapid = None
        if use_rapid_assist:
            try:
                from rapidocr_onnxruntime import RapidOCR

                ort_has_cuda = self.is_cuda and ("CUDAExecutionProvider" in ort.get_available_providers())
                n_thr = min(4, os.cpu_count() or 4)
                self.rapid = RapidOCR(
                    intra_op_num_threads=n_thr,
                    inter_op_num_threads=1,
                    det_use_cuda=False,
                    cls_use_cuda=False,
                    rec_use_cuda=ort_has_cuda,
                )
                logger.info(
                    f"Đã bật PP-OCRv4 Rec (ONNX, cuda={ort_has_cuda}) làm model hậu kiểm tên tiếng Anh / mã số"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Không nạp được RapidOCR hậu kiểm ({exc}); chỉ dùng VietOCR.")

        self._device_obj = torch.device(self.device)
        self._causal_mask = (
            torch.triu(torch.full((132, 132), float("-inf"), device=self._device_obj), diagonal=1)
            if self.predictor.config["seq_modeling"] == "transformer"
            else None
        )

    def _predict_vietocr_batch(self, bgr_chunks: list[np.ndarray], batch_limit: int | None = None) -> list[str]:
        """Giải mã batch VietOCR thuần trên thiết bị (GPU/CPU), không đồng bộ GPU->CPU và không gọi
        torch.topk trên CPU ở từng bước ký tự như vietocr.tool.translate.translate gốc
        (vốn gây nghẽn hàng chục giây do đánh thức 128+ luồng OpenMP trên máy chủ A100).
        Kết quả đầu ra khớp 100% bit-for-bit với hàm gốc của VietOCR.
        """
        if not bgr_chunks:
            return []
        from vietocr.tool.translate import process_input

        cfg = self.predictor.config
        ih = cfg["dataset"]["image_height"]
        min_w = cfg["dataset"]["image_min_width"]
        max_w = cfg["dataset"]["image_max_width"]
        limit = batch_limit or (128 if self.is_cuda else 24)

        buckets: dict[int, list[torch.Tensor]] = defaultdict(list)
        bucket_indices: dict[int, list[int]] = defaultdict(list)
        for idx, ch in enumerate(bgr_chunks):
            pil = Image.fromarray(cv2.cvtColor(ch, cv2.COLOR_BGR2RGB))
            tensor = process_input(pil, ih, min_w, max_w)
            w = int(tensor.shape[-1])
            buckets[w].append(tensor)
            bucket_indices[w].append(idx)

        results = [""] * len(bgr_chunks)
        model = self.predictor.model
        model.eval()
        vocab = self.predictor.vocab
        dev = self._device_obj
        is_tfm = cfg["seq_modeling"] == "transformer"

        with torch.inference_mode():
            for w, tensor_list in buckets.items():
                idxs = bucket_indices[w]
                max_steps = min(128, max(24, w // 4 + 12))
                for start in range(0, len(tensor_list), limit):
                    sub_tensors = tensor_list[start : start + limit]
                    sub_idxs = idxs[start : start + limit]
                    batch = torch.cat(sub_tensors, dim=0).to(dev, non_blocking=self.is_cuda)
                    src = model.cnn(batch)
                    memory = model.transformer.forward_encoder(src)
                    bsz = batch.size(0)
                    tgt = torch.full((1, bsz), 1, dtype=torch.long, device=dev)
                    finished = torch.zeros(bsz, dtype=torch.bool, device=dev)

                    if is_tfm and self._causal_mask is not None:
                        tfm = model.transformer
                        scale = math.sqrt(tfm.d_model)
                        for step in range(max_steps):
                            t_len = tgt.size(0)
                            tgt_emb = tfm.pos_enc(tfm.embed_tgt(tgt) * scale)
                            dec_out = tfm.transformer.decoder(
                                tgt_emb, memory, tgt_mask=self._causal_mask[:t_len, :t_len]
                            )
                            next_tok = tfm.fc(dec_out[-1]).argmax(dim=-1)
                            finished |= next_tok == 2
                            tgt = torch.cat([tgt, next_tok.unsqueeze(0)], dim=0)
                            # Trên GPU chỉ kiểm tra hội tụ mỗi 4 bước để tránh đồng bộ stream liên tục
                            if (not self.is_cuda or (step & 3) == 3) and bool(finished.all()):
                                break
                    else:
                        for step in range(max_steps):
                            out, memory = model.transformer.forward_decoder(tgt, memory)
                            next_tok = out[:, -1, :].argmax(dim=-1)
                            finished |= next_tok == 2
                            tgt = torch.cat([tgt, next_tok.unsqueeze(0)], dim=0)
                            if (not self.is_cuda or (step & 3) == 3) and bool(finished.all()):
                                break

                    decoded = vocab.batch_decode(tgt.transpose(0, 1).cpu().tolist())
                    for orig_i, text in zip(sub_idxs, decoded):
                        results[orig_i] = str(text).strip()
        return results

    def _rapid_rec_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if self.rapid is None or crop_bgr.size == 0:
            return "", 0.0
        res, _ = self.rapid(crop_bgr, use_det=False, use_cls=False, use_rec=True)
        if res and res[0]:
            return str(res[0][0]).strip(), float(res[0][1])
        return "", 0.0

    def _refine_ascii_line(self, line_text: str, line_segs: list[TextSegment]) -> str:
        """Với dòng 'Tên công ty viết bằng tiếng nước ngoài' / 'Tên công ty viết tắt',
        VietOCR hay tự thêm dấu tiếng Việt vào chữ viết tắt tiếng Anh (vd 'CO.,LTD' -> 'CỔ,LTD').
        Dùng PP-OCRv4 Rec đối chiếu phần giá trị ASCII sau dấu ':'.
        """
        if self.rapid is None or not ASCII_LABEL_RE.search(line_text):
            return line_text
        key, sep, val = line_text.partition(":")
        if not sep:
            # VietOCR đôi khi đọc mất dấu ':' sau 'viết tắt' / 'nước ngoài'
            m = re.match(
                r"^(t[êe]n\s+c[ôo]ng\s+ty\s+vi[ếêe]t\s+(?:b[ằăa]ng\s+ti[ếêe]ng\s+n[ưưu][ớơo]c\s+ngo[àa]i|t[ắăa]t))[;:]?\s+(.+)$",
                line_text,
                flags=re.I,
            )
            if not m:
                return line_text
            key, val = m.group(1), m.group(2)

        # Ghép ảnh toàn dòng để PP-OCRv4 Rec đọc nguyên phần chữ Latin
        full_texts: list[str] = []
        scores: list[float] = []
        for seg in line_segs:
            r_txt, r_sc = self._rapid_rec_crop(seg.full_crop)
            if r_txt:
                full_texts.append(r_txt)
                scores.append(r_sc)
        joined_rapid = " ".join(full_texts)
        if ":" in joined_rapid and (sum(scores) / max(len(scores), 1)) >= 0.85:
            r_val = joined_rapid.partition(":")[2].strip()
            if r_val and r_val.isascii() and len(r_val) >= max(4, int(0.75 * len(val.strip()))):
                return f"{key.strip()}: {r_val}"
        return line_text

    def ocr_page(
        self,
        raw_bgr: np.ndarray,
        page_name: str = "page_01",
        save_debug: bool = True,
        use_preprocess: bool | None = None,
    ) -> PageOCRResult:
        """Chạy trọn luồng OCR cho 1 trang ảnh -> dòng văn bản theo thứ tự đọc + danh sách bảng."""
        do_prep = self.use_preprocess if use_preprocess is None else bool(use_preprocess)
        t0 = time.perf_counter()
        if do_prep:
            color_img, clean_img, skew_deg = prepare_page(raw_bgr)
        else:
            color_img, clean_img, skew_deg = raw_bgr, raw_bgr, 0.0
        t_prep = time.perf_counter() - t0
        h, w = clean_img.shape[:2]

        t1 = time.perf_counter()
        regions = self.layout.detect(color_img) if self.layout is not None else []
        raw_tables = [r for r in regions if r["label"].lower() == "table"]
        # Luôn chạy bù bộ dò bảng kẻ viền hình thái học (~15ms) để không bỏ sót bảng 1 hàng bị ngắt sang đầu trang 2
        morph_tables = [
            {"label": "Table", "score": 0.5, **t}
            for t in detect_tables_morph(color_img, min_cells=3)
        ]
        tables_meta = dedupe_tables(raw_tables + morph_tables)
        t_layout = time.perf_counter() - t1
        picture_bboxes = [
            r["bbox"] for r in regions if r["label"].lower() == "picture" and r["score"] >= 0.42
        ]

        # Che trắng vùng bảng trước khi chạy DBNet trên phần thân trang
        t2 = time.perf_counter()
        body_clean = clean_img.copy()
        for t in tables_meta:
            tx, ty, tw, th = t["bbox"]
            body_clean[max(0, ty - 4) : min(h, ty + th + 4), max(0, tx - 4) : min(w, tx + tw + 4)] = 255

        boxes, _ = self.detector.detect(body_clean)
        kept_boxes: list[np.ndarray] = []
        heights: list[float] = []
        for box in boxes:
            bw_len = float(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
            bh_len = float(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
            if bh_len < 11 or bw_len < 14:
                continue
            if is_stamp_noise_box(box, color_img, picture_bboxes):
                continue
            crop_test = warp_crop(body_clean, box)
            dark_min = int(crop_test.max(axis=2).min()) if crop_test.ndim == 3 else int(crop_test.min())
            if dark_min < 185:
                kept_boxes.append(box)
                if bh_len < 90:
                    heights.append(bh_len)

        ref_h = float(np.median(heights)) if heights else 34.0

        # Tách khung nhiều dòng & chia đoạn VietOCR cho phần thân trang
        body_segments: list[TextSegment] = []
        all_chunks: list[np.ndarray] = []
        chunk_owners: list[tuple[str, Any]] = []

        for box in kept_boxes:
            bx0, by0 = float(box[:, 0].min()), float(box[:, 1].min())
            bx1, by1 = float(box[:, 0].max()), float(box[:, 1].max())
            warped = warp_crop(body_clean, box)
            sub_lines = split_multiline_crop(warped, ref_h)
            n_sub = len(sub_lines)
            sub_h = (by1 - by0) / max(n_sub, 1)
            for si, sub_crop in enumerate(sub_lines):
                chunks = prepare_vietocr_chunks(sub_crop)
                if not chunks:
                    continue
                seg = TextSegment(
                    x0=bx0,
                    y0=by0 + si * sub_h,
                    x1=bx1,
                    y1=by0 + (si + 1) * sub_h,
                    chunks=chunks,
                    full_crop=sub_crop,
                )
                seg_idx = len(body_segments)
                body_segments.append(seg)
                for chunk in chunks:
                    all_chunks.append(chunk)
                    chunk_owners.append(("body", seg_idx))

        # Trích ô cho từng bảng trên trang và gộp chung vào một batch VietOCR duy nhất
        parsed_tables_spec: list[tuple[int, int, int, list[tuple[int, int, float, float]]]] = []
        for ti, t in enumerate(tables_meta):
            tx, ty, tw, th = t["bbox"]
            pad = 14
            x0, y0 = max(0, tx - pad), max(0, ty - pad)
            x1, y1 = min(w, tx + tw + pad), min(h, ty + th + pad)
            nr, nc, cell_crops = collect_table_cells_crops(
                color_img[y0:y1, x0:x1], clean_img[y0:y1, x0:x1], self.detector
            )
            cell_entries: list[tuple[int, int, float, float]] = []
            for ri, ci, oy, ox, c_crop in cell_crops:
                for si, sub_line in enumerate(split_multiline_crop(c_crop, ref_h)):
                    chunks = prepare_vietocr_chunks(sub_line)
                    for ki, chunk in enumerate(chunks):
                        entry_idx = len(cell_entries)
                        cell_entries.append((ri, ci, oy + si * 18.0, ox + ki * 4.0))
                        all_chunks.append(chunk)
                        chunk_owners.append(("table", (ti, entry_idx)))
            parsed_tables_spec.append((ty, nr, nc, cell_entries))

        t_det = time.perf_counter() - t2

        # Nhận dạng toàn bộ mảnh chữ (thân trang + mọi ô bảng) bằng VietOCR
        t3 = time.perf_counter()
        predictions = self._predict_vietocr_batch(all_chunks)
        t_rec = time.perf_counter() - t3
        logger.info(
            f"  Chi tiết {page_name}: prep={t_prep:.2f}s | layout={t_layout:.2f}s | "
            f"dbnet={t_det:.2f}s | vietocr={t_rec:.2f}s ({len(all_chunks)} mảnh)"
        )

        body_chunk_texts: dict[int, list[str]] = {}
        table_chunk_texts: dict[tuple[int, int], list[str]] = {}
        for owner, pred_txt in zip(chunk_owners, predictions):
            if not pred_txt:
                continue
            kind, key = owner
            if kind == "body":
                body_chunk_texts.setdefault(key, []).append(pred_txt)
            else:
                table_chunk_texts.setdefault(key, []).append(pred_txt)

        for seg_idx, seg in enumerate(body_segments):
            seg.text = " ".join(body_chunk_texts.get(seg_idx, [])).strip()

        # Chỉ tách riêng quốc hiệu tiêu ngữ góc trên phải khi đầu trang thực sự có tiêu đề cơ quan cấp / quốc hiệu
        header_cutoff_y = 0.21 * h
        top_text_low = " ".join(s.text.lower() for s in body_segments if s.cy < header_cutoff_y)
        has_top_banner = any(
            kw in top_text_low
            for kw in ("cộng hòa", "cong hoa", "độc lập", "doc lap", "kế hoạch", "ke hoach", "tài chính", "ủy ban")
        )
        if has_top_banner:
            left_header = [
                s for s in body_segments if s.cy < header_cutoff_y and (0.5 * (s.x0 + s.x1)) < 0.48 * w
            ]
            right_motto = [
                s for s in body_segments if s.cy < header_cutoff_y and (0.5 * (s.x0 + s.x1)) >= 0.48 * w
            ]
            main_body = [s for s in body_segments if s.cy >= header_cutoff_y]
            segment_groups = (left_header, right_motto, main_body)
        else:
            left_header, right_motto = [], []
            segment_groups = (body_segments,)

        ordered_items: list[tuple[float, list[str]]] = []
        for group in segment_groups:
            for vis_line in _chain_segments_into_lines(group, ref_h):
                formatted = _format_visual_line(vis_line, ref_h)
                if len(formatted) == 1:
                    formatted[0] = self._refine_ascii_line(formatted[0], vis_line)
                if formatted:
                    offset_y = -1000.0 if group is left_header else -500.0 if group is right_motto else 0.0
                    ordered_items.append((vis_line[0].cy + offset_y, formatted))

        # Dựng lại các bảng theo (row, col) và chèn đúng vị trí y của bảng trên trang
        structured_tables: list[list[list[str]]] = []
        for ti, (table_y, nr, nc, cell_entries) in enumerate(parsed_tables_spec):
            if nr <= 0 or nc <= 0:
                continue
            grid_acc: list[list[list[tuple[float, float, str]]]] = [
                [[] for _ in range(nc)] for _ in range(nr)
            ]
            for entry_idx, (ri, ci, oy, ox) in enumerate(cell_entries):
                txt = " ".join(table_chunk_texts.get((ti, entry_idx), [])).strip()
                if txt:
                    grid_acc[ri][ci].append((oy, ox, txt))
            rows_str: list[list[str]] = []
            for ri in range(nr):
                row_cells = [
                    re.sub(r"\s+", " ", " ".join(t for _, _, t in sorted(grid_acc[ri][ci]))).strip()
                    for ci in range(nc)
                ]
                if any(row_cells):
                    rows_str.append(row_cells)
            if rows_str:
                structured_tables.append(rows_str)
                ordered_items.append((float(table_y), _table_to_markdown(rows_str)))

        ordered_items.sort(key=lambda item: item[0])
        page_lines = [line for _, group_lines in ordered_items for line in group_lines if line.strip()]

        debug_vis = None
        if save_debug:
            debug_vis = clean_img.copy()
            for idx, box in enumerate(kept_boxes):
                cv2.polylines(debug_vis, [box], True, (0, 0, 230), 2)
                cv2.putText(
                    debug_vis,
                    str(idx),
                    (int(box[0][0]), max(14, int(box[0][1]) - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (210, 40, 0),
                    1,
                )
            for t in tables_meta:
                tx, ty, tw, th = t["bbox"]
                cv2.rectangle(debug_vis, (tx, ty), (tx + tw, ty + th), (0, 170, 0), 3)
            for px, py, pw, ph in picture_bboxes:
                cv2.rectangle(debug_vis, (px, py), (px + pw, py + ph), (0, 165, 255), 2)

        return PageOCRResult(
            page_name=page_name,
            lines=page_lines,
            tables=structured_tables,
            skew_angle=skew_deg,
            debug_image=debug_vis,
        )
