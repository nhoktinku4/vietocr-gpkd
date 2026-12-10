#!/usr/bin/env python3
"""Chương trình OCR Giấy phép kinh doanh (Doanh nghiệp & Hộ kinh doanh) bằng VietOCR
kết hợp tổ hợp model:
  - Docling Layout Heron (RT-DETR): nhận diện vùng bảng (Table) & vùng con dấu/quốc huy (Picture)
  - PP-OCRv4 DBNet (ONNX): phát hiện polygon từng dòng/cụm chữ + chia lưới ô bảng
  - VietOCR (vgg_transformer / vgg_seq2seq): nhận dạng chữ tiếng Việt chính xác trên CPU/GPU
  - PP-OCRv4 Rec (ONNX): hậu kiểm tên tiếng Anh / chữ viết tắt ASCII (CO.,LTD...)

Cách dùng:
  python main.py                                           # chạy toàn bộ /home/shirozix/code/vietocr-gpkd/data
  python main.py /home/shirozix/code/vietocr-gpkd/data --pair-pages   # tự động ghép thêm bản gộp trang 1+2
  python main.py data/IMG_0736.jpg data/IMG_0738.jpg       # ghép nhiều ảnh thuộc cùng 1 giấy thành 1 JSON
  python main.py data/image.png --vietocr-model vgg_seq2seq
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Sequence

import cv2

from extractor import (
    LLMTextExtractor,
    extract_from_pages,
    load_templates,
    norm,
)
from image_io import PDF_DPI, SUPPORTED_SUFFIXES, iter_images, parse_page_spec
from logger import logger, request_id_context
from vietocr_engine import PageOCRResult, VietOCREngine

HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = HERE / "data"
DEFAULT_OUTPUT_DIR = HERE / "output_flow"


def _is_continuation_page(page: PageOCRResult) -> bool:
    """Trang tiếp nối của GPKD nhiều trang (như IMG_0738.jpg): không có quốc hiệu / tiêu đề 'GIẤY CHỨNG NHẬN...'."""
    head = " ".join(norm(l) for l in page.lines[:10])
    has_header = any(
        k in head
        for k in (
            "giay chung nhan dang ky",
            "cong hoa xa hoi chu nghia",
            "so ke hoach va dau tu",
            "so tai chinh",
            "phong tai chinh",
        )
    )
    return not has_header


def _write_outputs(
    output_dir: Path,
    pages: list[PageOCRResult],
    ocr_text: str,
    extracted: dict[str, Any],
    save_debug: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "text.txt").write_text(ocr_text + "\n", encoding="utf-8")
    (output_dir / "extract.json").write_text(
        json.dumps(extracted, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if save_debug:
        for idx, page in enumerate(pages, 1):
            if page.debug_image is not None:
                fname = (
                    f"{idx:02d}_{page.page_name}_detected.png"
                    if len(pages) > 1
                    else f"{page.page_name}_detected.png"
                )
                cv2.imwrite(str(output_dir / fname), page.debug_image)


def run_flow(
    source: str | Path | Sequence[str | Path],
    output: str | Path | None = None,
    engine: VietOCREngine | None = None,
    templates: dict[str, dict[str, Any]] | None = None,
    *,
    dpi: int = PDF_DPI,
    pages_spec: str = "",
    save_debug: bool = True,
    use_preprocess: bool | None = None,
    llm_extractor: LLMTextExtractor | None = None,
) -> dict[str, Any]:
    """OCR một giấy phép kinh doanh (1 file PDF/ảnh hoặc danh sách các file ảnh trang theo thứ tự)."""
    raw_sources = source if isinstance(source, (list, tuple)) else [source]
    sources = [Path(p).expanduser().resolve() for p in raw_sources]
    req_token = request_id_context.set(sources[0].name)
    started = time.perf_counter()

    try:
        for path in sources:
            if not path.is_file():
                raise FileNotFoundError(f"Không tìm thấy file: {path}")
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"Định dạng không hỗ trợ ({path.suffix}): {path}")

        out_dir = Path(output) if output else DEFAULT_OUTPUT_DIR / sources[0].stem
        engine = engine or VietOCREngine()
        templates = templates or load_templates()
        selected_pages = parse_page_spec(pages_spec)

        logger.info(f"Bắt đầu OCR ({engine.model_name}): {', '.join(p.name for p in sources)}")
        page_results: list[PageOCRResult] = []
        for path in sources:
            for page_name, bgr in iter_images(path, dpi=dpi, selected_pages=selected_pages):
                t_page = time.perf_counter()
                page_res = engine.ocr_page(
                    bgr,
                    page_name=page_name,
                    save_debug=save_debug,
                    use_preprocess=use_preprocess,
                )
                logger.info(
                    f"Trang {page_name}: {len(page_res.lines)} dòng, {len(page_res.tables)} bảng, "
                    f"góc xoay={page_res.skew_angle:+.2f}° ({time.perf_counter() - t_page:.2f}s)"
                )
                page_results.append(page_res)

        if not page_results:
            raise ValueError("Đầu vào không có trang/ảnh hợp lệ để xử lý.")

        ocr_text, extracted = extract_from_pages(page_results, templates)
        if llm_extractor is not None:
            extracted = llm_extractor.extract(ocr_text, templates)

        _write_outputs(out_dir, page_results, ocr_text, extracted, save_debug=save_debug)
        elapsed = round(time.perf_counter() - started, 2)
        logger.info(f"Hoàn tất {len(page_results)} trang trong {elapsed:.2f}s -> {out_dir / 'extract.json'}")
        logger.info("Kết quả trích xuất: %s", json.dumps(extracted, ensure_ascii=False))
        return {
            "source": ", ".join(map(str, sources)),
            "pages": len(page_results),
            "page_results": page_results,
            "seconds": elapsed,
            "text": ocr_text,
            "extracted": extracted,
            "output_dir": str(out_dir),
        }
    except Exception:
        logger.exception(f"Xử lý thất bại: {', '.join(map(str, sources))}")
        raise
    finally:
        request_id_context.reset(req_token)


def write_timings(output_dir: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    total = sum(float(r["seconds"]) for r in rows)
    n_pages = sum(int(r["pages"]) for r in rows)
    with open(out / "timing_report.csv", "w", encoding="utf-8-sig") as f:
        f.write("file,pages,seconds,seconds_per_page\n")
        for r in rows:
            spp = float(r["seconds"]) / max(int(r["pages"]), 1)
            f.write(f'"{r["file"]}",{r["pages"]},{r["seconds"]:.2f},{spp:.2f}\n')
        f.write(f"\nTỔNG ({len(rows)} mục),{n_pages},{total:.2f},{total / max(n_pages, 1):.2f}\n")
        f.write(f"trung bình / file,,{total / len(rows):.2f},\n")
        f.write(f"trung bình / trang,,{total / max(n_pages, 1):.2f},\n")


def run_batch(
    data_dir: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    engine: VietOCREngine | None = None,
    *,
    dpi: int = PDF_DPI,
    save_debug: bool = True,
    pair_pages: bool = False,
    llm_extractor: LLMTextExtractor | None = None,
) -> int:
    """Chạy batch toàn bộ file ảnh/PDF trong thư mục data_dir."""
    root = Path(data_dir).expanduser().resolve()
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        logger.warning(f"Không tìm thấy file ảnh/PDF nào trong {root}")
        return 1

    logger.info(f"Tìm thấy {len(files)} file trong {root}")
    engine = engine or VietOCREngine()
    templates = load_templates()
    out_root = Path(output_dir).expanduser().resolve()

    failed = 0
    total_pages = 0
    started = time.perf_counter()
    used_names: set[str] = set()
    timings: list[dict[str, Any]] = []
    history: list[tuple[Path, str, dict[str, Any]]] = []

    for index, source in enumerate(files, 1):
        rel = str(source.relative_to(root))
        logger.info(f"[{index}/{len(files)}] {rel}")
        name, suffix_no = source.stem, 2
        while name in used_names:
            name, suffix_no = f"{source.stem}_{suffix_no}", suffix_no + 1
        used_names.add(name)

        try:
            res = run_flow(
                source,
                out_root / name,
                engine,
                templates,
                dpi=dpi,
                save_debug=save_debug,
                llm_extractor=llm_extractor,
            )
            total_pages += res["pages"]
            timings.append({"file": rel, "pages": res["pages"], "seconds": res["seconds"]})
            write_timings(out_root, timings)
            history.append((source, name, res))
        except Exception:  # noqa: BLE001
            failed += 1

    # Nếu bật --pair-pages: tự phát hiện ảnh lẻ là trang 2 nối tiếp của ảnh ngay trước (vd IMG_0736 + IMG_0738)
    # để xuất thêm bản gộp đầy đủ mà không cần chạy OCR lại!
    if pair_pages and len(history) >= 2:
        idx = 0
        while idx < len(history) - 1:
            src_a, name_a, res_a = history[idx]
            group_pages: list[PageOCRResult] = list(res_a["page_results"])
            group_names = [name_a]
            j = idx + 1
            while j < len(history):
                src_b, name_b, res_b = history[j]
                if (
                    src_b.parent == src_a.parent
                    and src_a.suffix.lower() != ".pdf"
                    and src_b.suffix.lower() != ".pdf"
                    and len(res_b["page_results"]) == 1
                    and _is_continuation_page(res_b["page_results"][0])
                ):
                    group_pages.extend(res_b["page_results"])
                    group_names.append(name_b)
                    j += 1
                else:
                    break
            if len(group_names) > 1:
                merged_name = f"{group_names[0]}__merged_{group_names[-1]}"
                merged_dir = out_root / merged_name
                merged_text, merged_json = extract_from_pages(group_pages, templates)
                if llm_extractor is not None:
                    merged_json = llm_extractor.extract(merged_text, templates)
                _write_outputs(merged_dir, group_pages, merged_text, merged_json, save_debug=False)
                logger.info(
                    f"Đã tự động gộp {len(group_names)} trang liên tiếp ({' + '.join(group_names)}) "
                    f"-> {merged_dir / 'extract.json'}"
                )
            idx = j

    logger.info(
        f"Tổng kết batch: {len(files)} file ({failed} lỗi), {total_pages} trang "
        f"trong {time.perf_counter() - started:.2f}s -> {out_root}"
    )
    return failed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "source",
        type=Path,
        nargs="*",
        default=[DEFAULT_DATA_DIR],
        help="File PDF/ảnh, thư mục chạy batch (mặc định: ./data), hoặc nhiều ảnh thuộc cùng một GPKD",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thư mục lưu kết quả (mặc định: ./output_flow)",
    )
    parser.add_argument(
        "--vietocr-model",
        choices=["vgg_transformer", "vgg_seq2seq"],
        default="vgg_transformer",
        help="Model VietOCR: vgg_transformer (chính xác nhất, mặc định) hoặc vgg_seq2seq (nhanh hơn ~3x trên CPU)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Thiết bị chạy model: cuda, cuda:0, auto hoặc cpu (mặc định: VIETOCR_DEVICE hoặc cuda, tự lùi về cpu nếu không có GPU)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=PDF_DPI,
        help=f"DPI khi render PDF (mặc định: {PDF_DPI})",
    )
    parser.add_argument(
        "--pages",
        default="",
        help="Chọn trang PDF cần OCR, ví dụ '1,2' hoặc '1-3' (mặc định: tất cả)",
    )
    parser.add_argument(
        "--pair-pages",
        action="store_true",
        help="Khi chạy batch thư mục: tự nhận diện trang ảnh tiếp nối (trang 2 không tiêu đề) để xuất thêm bản JSON gộp",
    )
    parser.add_argument(
        "--no-preprocess",
        "--no-prep",
        dest="no_preprocess",
        action="store_true",
        help="Bỏ hoàn toàn bước tiền xử lý ảnh (không phóng to, không khử nền hoa văn, không xoay thẳng)",
    )
    parser.add_argument(
        "--no-docling",
        action="store_true",
        help="Tắt model Docling Layout Heron, chỉ dùng bộ dò bảng hình thái học OpenCV",
    )
    parser.add_argument(
        "--no-rapid",
        action="store_true",
        help="Tắt model hậu kiểm PP-OCRv4 Rec cho tên tiếng Anh/viết tắt ASCII",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Không lưu ảnh debug *_detected.png",
    )
    parser.add_argument(
        "--extractor",
        choices=["rule", "llm"],
        default="rule",
        help="Bộ trích xuất JSON từ text VietOCR: rule (offline, mặc định) hoặc llm (qua OpenAI-compatible API)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="URL OpenAI-compatible server khi dùng --extractor llm (vd: http://127.0.0.1:8007/v1)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Tên model trên LLM server khi dùng --extractor llm",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    sources = args.source
    output_dir = args.output_dir.expanduser().resolve()

    engine = VietOCREngine(
        vietocr_model=args.vietocr_model,
        device=args.device,
        use_docling=not args.no_docling,
        use_rapid_assist=not args.no_rapid,
        use_preprocess=False if args.no_preprocess else None,
    )
    llm_ext = (
        LLMTextExtractor(base_url=args.llm_url, model=args.llm_model)
        if args.extractor == "llm"
        else None
    )

    if len(sources) == 1 and sources[0].expanduser().is_dir():
        failed = run_batch(
            sources[0],
            output_dir,
            engine,
            dpi=args.dpi,
            save_debug=not args.no_debug,
            pair_pages=args.pair_pages,
            llm_extractor=llm_ext,
        )
        return 1 if failed else 0

    if any(p.expanduser().is_dir() for p in sources):
        raise SystemExit("Khi truyền nhiều đường dẫn đầu vào, tất cả phải là file (các trang của cùng 1 giấy).")

    try:
        target_sub = output_dir / sources[0].stem
        run_flow(
            sources if len(sources) > 1 else sources[0],
            target_sub,
            engine,
            dpi=args.dpi,
            pages_spec=args.pages,
            save_debug=not args.no_debug,
            llm_extractor=llm_ext,
        )
    except Exception:  # noqa: BLE001
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
