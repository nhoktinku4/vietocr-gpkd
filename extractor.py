"""Trích xuất dữ liệu có cấu trúc từ văn bản & bảng OCR của Giấy phép kinh doanh
(Giấy chứng nhận đăng ký doanh nghiệp & Giấy chứng nhận đăng ký hộ kinh doanh)
theo đúng schema json/doanh_nghiep.json và json/ho_kinh_doanh.json.

Hỗ trợ 2 chế độ:
- rule (mặc định, 100% offline trên CPU): so khớp nhãn mờ chịu lỗi mất dấu / mất dấu ':',
  tách mục theo cấu trúc pháp lý GPKD, đọc bảng thành viên/ngành nghề, lọc khối người ký & con dấu.
- llm (tùy chọn khi có server OpenAI-compatible như vLLM/Ollama): gửi text + bảng Markdown để trích JSON.
"""

from __future__ import annotations

import copy
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from logger import logger
from vietocr_engine import PageOCRResult

HERE = Path(__file__).resolve().parent
JSON_DIR = HERE / "json"


def load_templates(json_dir: str | Path = JSON_DIR) -> dict[str, dict[str, Any]]:
    base = Path(json_dir)
    templates: dict[str, dict[str, Any]] = {}
    for kind in ("doanh_nghiep", "ho_kinh_doanh"):
        with open(base / f"{kind}.json", encoding="utf-8") as f:
            templates[kind] = json.load(f)
    return templates


# ----------------------------------------------------------------- chuẩn hóa chuỗi & sửa lỗi dấu phổ biến
def norm_map(text: str) -> tuple[str, list[int]]:
    """Chuẩn hóa bỏ dấu, chữ thường, gộp khoảng trắng; trả kèm ánh xạ vị trí về chuỗi gốc."""
    out: list[str] = []
    pos: list[int] = []
    for idx, ch in enumerate(text):
        mapped = "d" if ch in "đĐ" else ch
        for c in unicodedata.normalize("NFD", mapped):
            if unicodedata.category(c) == "Mn":
                continue
            c_low = " " if c.isspace() else c.lower()
            if c_low == " " and (not out or out[-1] == " "):
                continue
            out.append(c_low)
            pos.append(idx)
    while out and out[-1] == " ":
        out.pop()
        pos.pop()
    return "".join(out), pos


def norm(text: str | None) -> str:
    return norm_map(text or "")[0]


def clean_str(text: str | None) -> str:
    if not text:
        return ""
    kept = "".join(
        c
        for c in text
        if c.isascii() or unicodedata.name(c, "").startswith("LATIN") or c in "–—“”‘’"
    )
    return re.sub(r"\s+", " ", kept).strip(" -–|")


ADMIN_WORDS = [
    "Việt Nam", "Thành phố", "Tỉnh", "Quận", "Huyện", "Thị xã", "Phường", "Thị trấn",
    "Xã", "Khóm", "Ấp", "Khu phố", "Thôn", "Đường", "Hẻm", "Ngõ", "Ngách", "Lô", "Tầng", "Tòa nhà",
    "Khu công nghiệp", "Khu đô thị",
    "Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Bạc Liêu", "Cà Mau",
    "Sóc Trăng", "Kiên Giang", "An Giang", "Đồng Tháp", "Vĩnh Long", "Trà Vinh", "Bến Tre",
    "Tiền Giang", "Long An", "Hậu Giang", "Bình Dương", "Đồng Nai", "Bà Rịa", "Vũng Tàu",
    "Tây Ninh", "Bình Phước", "Lâm Đồng", "Đà Lạt", "Khánh Hòa", "Nha Trang", "Bình Thuận",
    "Ninh Thuận", "Đắk Lắk", "Gia Lai", "Kon Tum", "Quảng Nam", "Quảng Ngãi", "Bình Định",
    "Phú Yên", "Thừa Thiên Huế", "Huế", "Quảng Trị", "Quảng Bình", "Hà Tĩnh", "Nghệ An",
    "Thanh Hóa", "Ninh Bình", "Nam Định", "Thái Bình", "Hưng Yên", "Hải Dương", "Bắc Ninh",
    "Bắc Giang", "Quảng Ninh", "Vĩnh Phúc", "Phú Thọ", "Thái Nguyên", "Lạng Sơn",
    "Hóc Môn", "Củ Chi", "Thủ Đức", "Gò Vấp", "Tân Bình", "Tân Phú", "Bình Thạnh", "Phú Nhuận",
    "Sơn Tịnh", "Tịnh Phong", "Phú Thọ Hòa", "Điện Biên Phủ",
]
DOC_WORDS = [
    "Thẻ căn cước công dân", "Căn cước công dân", "Thẻ căn cước", "Căn cước",
    "Giấy chứng minh nhân dân", "Chứng minh nhân dân", "Hộ chiếu",
    "Cục Cảnh sát quản lý hành chính về trật tự xã hội",
    "Cục Cảnh sát đăng ký quản lý cư trú và dữ liệu quốc gia về dân cư",
    "Công an", "Giám đốc", "Tổng giám đốc", "Phó giám đốc",
    "Chủ tịch hội đồng thành viên", "Chủ tịch hội đồng quản trị",
    "Chủ tịch công ty", "Chủ doanh nghiệp", "Kinh", "Nam", "Nữ",
]
COMPANY_WORDS = [
    "Công ty", "Trách nhiệm hữu hạn", "Một thành viên", "Hai thành viên trở lên", "Cổ phần",
    "Doanh nghiệp tư nhân", "Xây dựng", "Thương mại", "Dịch vụ", "Xuất nhập khẩu",
    "Sản xuất", "Đầu tư", "Phát triển", "Kỹ thuật", "Công nghệ", "Vận tải", "Du lịch",
    "Tư vấn", "Thiết kế", "Bất động sản", "Nông nghiệp", "Thủy sản", "Môi trường",
    "Giải pháp", "Quốc tế", "Tập đoàn",
]


def _build_vocab(words: list[str]) -> list[tuple[int, dict[str, str]]]:
    by_len: dict[int, dict[str, str]] = {}
    for w in words:
        by_len.setdefault(len(w.split()), {})[norm(w)] = w
    return sorted(by_len.items(), reverse=True)


VOCAB = {
    "admin": _build_vocab(ADMIN_WORDS + DOC_WORDS),
    "company": _build_vocab(COMPANY_WORDS + ADMIN_WORDS),
}


def fix_words(text: str | None, kind: str = "admin") -> str | None:
    """Khôi phục dấu tiếng Việt cho từ hành chính / địa danh / loại giấy tờ thông dụng."""
    if not text:
        return None
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        for n, table in VOCAB[kind]:
            chunk = words[i : i + n]
            if len(chunk) < n:
                continue
            core = [re.sub(r"^\W+|\W+$", "", w) for w in chunk]
            if not all(core):
                continue
            right = table.get(norm(" ".join(core)))
            if right and n == 1:
                nxt = words[i + n] if i + n < len(words) else ""
                # Từ đơn chỉ sửa khi mất hết dấu hoặc đứng ngay trước số/tên viết hoa
                ok = core[0].isascii()
                if kind == "admin" and len(words) > 1:
                    ok = (ok and (nxt[:1].isupper() or nxt[:1].isdigit())) or (
                        norm(core[0]) in {"thanh", "tinh", "quan", "phuong", "xa", "huyen"}
                        and (nxt[:1].isupper() or nxt[:1].isdigit())
                    )
                if not ok:
                    right = None
            if right:
                lead = re.match(r"^\W*", chunk[0]).group(0)  # type: ignore[union-attr]
                tail = re.search(r"\W*$", chunk[-1]).group(0)  # type: ignore[union-attr]
                src = " ".join(core)
                if src.isupper():
                    right = right.upper()
                elif src[:1].isupper() and not right[:1].isupper():
                    right = right[:1].upper() + right[1:]
                out.append(lead + right + tail)
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


def upper_if_mostly(s: str | None) -> str | None:
    if not s:
        return None
    letters = [c for c in s if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) > 0.6 * len(letters):
        return s.upper()
    return s


def format_place(s: str | None) -> str | None:
    if not s:
        return None
    fixed = fix_words(clean_str(s).replace(";", ","), "admin")
    if not fixed:
        return None
    # Sửa lỗi riêng hay gặp do bóng mờ/nền trên địa danh
    fixed = re.sub(r"\b[ÁÀẢÃẠÂẤẦẨẪẬ]p(?=\s+[A-ZĐÀ-Ỹ0-9])", "Ấp", fixed)
    fixed = re.sub(r"\bPhú Thọ Hoà\b", "Phú Thọ Hoà", fixed)
    fixed = re.sub(r"\bXã Tính Phong\b", "Xã Tịnh Phong", fixed)
    fixed = re.sub(r"\bPhan Huy [IT]ch\)?\b", "Phan Huy Ích,", fixed)
    fixed = re.sub(r",\s*,+", ",", fixed)
    m = re.search(r"\bViệt\s+Nam\b", fixed, re.I)
    if m:
        segs = [g.strip(" .;") for g in fixed[: m.start()].split(",") if g.strip(" .;")]
        last_prov = max(
            (i for i, g in enumerate(segs) if norm(g).startswith(("thanh pho", "tinh "))),
            default=len(segs) - 1,
        )
        fixed = ", ".join(segs[: last_prov + 1] + ["Việt Nam"])
    return re.sub(r"\b(\w+)\s+\1\b", r"\1", fixed)


def clean_ascii_company(s: str | None) -> str | None:
    """Chuẩn hóa tên tiếng Anh / tên viết tắt công ty (sửa lỗi VietOCR tự gắn dấu tiếng Việt vào CO.,LTD)."""
    if not s:
        return None
    val = clean_str(s)
    # Bỏ dấu tiếng Việt bị nhận nhầm trong tên tiếng Anh / viết tắt
    val_nfd = unicodedata.normalize("NFD", val).replace("đ", "d").replace("Đ", "D")
    ascii_val = "".join(c for c in val_nfd if not unicodedata.combining(c))
    ascii_val = ascii_val.upper()
    ascii_val = re.sub(r"\bCO[.,\s]*LLD\b", "CO.,LTD", ascii_val)
    ascii_val = re.sub(r"\bCO\s*[.,]\s*LTD\b", "CO.,LTD", ascii_val)
    ascii_val = re.sub(r"\bCO\.LTD\b", "CO.,LTD", ascii_val)
    return re.sub(r"\s+", " ", ascii_val).strip(" ;:.,") + ("." if val.rstrip().endswith(".") and not ascii_val.endswith("LTD") else "")


# ----------------------------------------------------------------- nhận diện nhãn & khối chữ ký
LABELS: dict[str, list[str]] = {
    "ma_so": ["ma so doanh nghiep"],
    "lan_dau": ["dang ky lan dau"],
    "thay_doi": ["dang ky thay doi lan thu", "dang ky thay doi"],
    "ten_vn": ["ten cong ty viet bang tieng viet"],
    "ten_nn": ["ten cong ty viet bang tieng nuoc ngoai"],
    "ten_vt": ["ten cong ty viet tat"],
    "dien_thoai": ["dien thoai", "so dien thoai", "telephone", "tel"],
    "fax": ["fax"],
    "email": ["email", "e-mail"],
    "website": ["website", "web site"],
    "von": ["von dieu le"],
    "bang_chu": ["bang chu"],
    "ma_so_hkd": ["ma so ho kinh doanh", "ma so thue"],
    "so_dk_hkd": ["so dang ky ho kinh doanh", "ma so dang ky ho kinh doanh", "so giay chung nhan dang ky ho kinh doanh"],
    "ten_hkd": ["ten ho kinh doanh", "ten ho kinh doanh viet bang tieng viet"],
    "dia_diem": ["dia diem kinh doanh", "dia chi tru so ho kinh doanh", "dia chi kinh doanh"],
    "von_kd": ["von kinh doanh"],
    "nganh": ["nganh nghe kinh doanh", "nganh, nghe kinh doanh"],
    "ho_ten": ["ho va ten", "ho ten"],
    "gioi_tinh": ["gioi tinh"],
    "chuc_danh": ["chuc danh"],
    "ngay_sinh": ["sinh ngay", "ngay sinh"],
    "dan_toc": ["dan toc"],
    "quoc_tich": ["quoc tich"],
    "loai_giay_to": [
        "loai giay to phap ly cua ca nhan",
        "loai giay to chung thuc ca nhan",
        "loai giay to",
    ],
    "so_giay_to": [
        "so giay to phap ly cua ca nhan",
        "so giay to chung thuc ca nhan",
        "so giay chung thuc ca nhan",
        "so can cuoc cong dan",
        "so cmnd",
        "so dinh danh ca nhan",
        "so giay to",
    ],
    "ngay_cap": ["ngay cap"],
    "noi_cap": ["noi cap"],
    "thuong_tru": ["dia chi thuong tru", "noi dang ky ho khau thuong tru"],
    "lien_lac": ["dia chi lien lac", "cho o hien tai"],
    "phan_von": ["gia tri phan von gop", "phan von gop", "gia tri von gop"],
    "ty_le": ["ty le"],
}

ALIASES: list[tuple[str, str]] = sorted(
    [(alias, field) for field, al_list in LABELS.items() for alias in al_list],
    key=lambda x: len(x[0]),
    reverse=True,
)

SECTION_RE = re.compile(r"^\s*(\d{1,2})\s*[.,](?!\d)\s*(\D.+)$")
SIGNATURE_BLOCK_RE = re.compile(
    r"^(kt\.?\s*trưởng\s*phòng|tl\.?\s*trưởng\s*phòng|trưởng\s*phòng|phó\s*trưởng\s*phòng|"
    r"tm\.?\s*ủy\s*ban\s*nhân\s*dân|kt\.?\s*chủ\s*tịch|chủ\s*tịch|phó\s*chủ\s*tịch)\b",
    re.I,
)
SIGNATURE_NORM_SET = (
    "kt truong phong",
    "tl truong phong",
    "truong phong",
    "pho truong phong",
    "tm uy ban nhan dan",
    "kt chu tich",
)


def is_signature_heading(line: str) -> bool:
    """Dòng mở đầu khối chữ ký & con dấu ở cuối giấy ('TRƯỞNG PHÒNG', 'KT. TRƯỞNG PHÒNG'...)."""
    n = re.sub(r"^[\W_]+", "", norm(line))
    if SIGNATURE_BLOCK_RE.match(line.strip()):
        return True
    return any(n == sig or n.startswith(sig + " ") for sig in SIGNATURE_NORM_SET)


def strip_page_signature(lines: list[str]) -> tuple[list[str], str | None]:
    """Tách bỏ khối chữ ký cán bộ cấp giấy ở cuối mỗi trang; trả kèm tên người ký nếu thấy."""
    total = len(lines)
    for idx, line in enumerate(lines):
        # Khối chữ ký luôn nằm ở nửa dưới danh sách dòng của trang (hoặc sau các mục thông tin)
        if idx >= max(2, int(total * 0.45)) and is_signature_heading(line):
            tail = [clean_str(x) for x in lines[idx + 1 :] if clean_str(x)]
            signer = tail[-1] if tail else None
            return lines[:idx], signer
    return lines, None


def match_label_key(raw_key: str) -> str | None:
    k = re.sub(r"^[\W\d_]+", "", norm(raw_key))
    if not k:
        return None
    best_field: str | None = None
    best_score = 0.0
    for alias, field in ALIASES:
        ratio = SequenceMatcher(None, k, alias).ratio()
        if ratio > best_score:
            best_score = ratio
            best_field = field
    return best_field if best_score >= 0.82 else None


def parse_labeled_line(line: str) -> tuple[str | None, str | None]:
    """Tách (field, value) từ một dòng, chịu được cả trường hợp VietOCR đọc ':' thành ';'
    hoặc làm mất hẳn dấu ':' sau nhãn.
    """
    # 1. Có dấu ':' hoặc ';' ở phần nhãn đầu dòng
    m_sep = re.match(r"^([^:;]{2,55})[:;]\s*(.*)$", line)
    if m_sep:
        field = match_label_key(m_sep.group(1))
        if field is not None:
            val = m_sep.group(2).strip(" ,;.")
            return field, (val if val else None)

    # 2. Mất dấu ':' (vd: 'Tên công ty viết bằng tiếng nước ngoài THANH DANH LOC...',
    #    'Số giấy chứng thực cá nhân 024237516', 'Giới tính Nam')
    n_str, pos = norm_map(line)
    # Bỏ ký tự đầu dòng như '* ' hoặc '3. '
    prefix_match = re.match(r"^(\d{1,2}\s+)?", n_str)
    offset = prefix_match.end() if prefix_match else 0
    sub_n = n_str[offset:]
    for alias, field in ALIASES:
        if len(alias) < 6 and alias not in {"fax", "email"}:
            continue
        if sub_n == alias:
            return field, None
        if sub_n.startswith(alias + " "):
            val_norm_idx = offset + len(alias) + 1
            if val_norm_idx < len(pos):
                raw_val = line[pos[val_norm_idx] :].lstrip(" :;,-").strip(" ,;.")
                return field, (raw_val if raw_val else None)
    return None, None


def is_labeled_line(line: str) -> bool:
    field, _ = parse_labeled_line(line)
    return field is not None


def split_inline_labels(line: str) -> list[str]:
    """Tách nhãn bị dính vào cuối dòng trước (vd: '...Việt Nam Giới tính: Nam')."""
    n_str, pos = norm_map(line)
    for alias, _ in ALIASES:
        if len(alias) <= 6:
            continue
        m = re.search(rf"(?<=\S)\s+({re.escape(alias)})\s*[:;]", n_str)
        if m and not re.fullmatch(r"[\W\d_]*", n_str[: m.start(1)]):
            cut = pos[m.start(1)]
            return split_inline_labels(line[:cut].rstrip()) + split_inline_labels(line[cut:])
    return [line]


def join_wrapped_lines(raw_lines: list[str], wrap_len: int = 36) -> list[str]:
    """Nối dòng giá trị bị xuống dòng (tên công ty dài, địa chỉ dài, giá trị nằm ở dòng kế sau nhãn ':')."""
    expanded: list[str] = []
    for raw in raw_lines:
        cleaned = clean_str(raw)
        if not cleaned or cleaned.startswith("|"):
            continue
        for part in split_inline_labels(cleaned):
            if part:
                expanded.append(part)

    joined: list[str] = []
    for line in expanded:
        if not joined:
            joined.append(line)
            continue
        prev = joined[-1]
        prev_field, prev_val = parse_labeled_line(prev)
        curr_is_label = is_labeled_line(line)
        curr_is_sec = bool(SECTION_RE.match(line))

        if curr_is_label or curr_is_sec:
            joined.append(line)
            continue

        # Không nối dòng mới vào sau Fax:/Email:/Website: trống
        if prev_field in ("fax", "email", "website") and not prev_val:
            joined.append(line)
            continue

        should_join = False
        if prev_field is not None and prev_val is None:
            # Dòng trước là nhãn chưa có giá trị (vd 'Sinh ngày:') -> dòng này là giá trị ('25/11/1991')
            should_join = True
        elif prev_field in ("ten_vn", "ten_nn", "ten_vt", "ten_hkd", "thuong_tru", "lien_lac", "dia_diem"):
            # Trường tên công ty hoặc địa chỉ dài bị ngắt xuống dòng
            if len(prev) >= wrap_len or not prev.endswith("."):
                should_join = True
        elif not prev_field and not SECTION_RE.match(prev) and len(prev) >= wrap_len:
            should_join = True

        if should_join:
            sep = ": " if (prev_field is not None and prev_val is None and not prev.endswith((":", ";"))) else " "
            joined[-1] = f"{prev}{sep}{line}"
        else:
            joined.append(line)
    return joined


# ----------------------------------------------------------------- chuẩn hóa kiểu dữ liệu đầu ra
def to_date_dmy(s: str | None) -> str | None:
    """Chuyển ngày về định dạng dd/mm/yyyy theo mẫu json/*.json."""
    if not s:
        return None
    m = re.search(r"(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})", s)
    if not m:
        m = re.search(r"ngay\s*(\d{1,2})\s*thang\s*(\d{1,2})\s*nam\s*(\d{4})", norm(s))
    if not m:
        return None
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2100):
        return None
    return f"{day:02d}/{month:02d}/{year:04d}"


def format_capital_str(s: str | None) -> str | None:
    """Giữ chuỗi vốn như trên giấy ('5.000.000.000 đồng'), lọc rác đầu/cuối."""
    if not s:
        return None
    m = re.search(r"(\d{1,3}(?:[.,]\d{3})+|\d{5,})(?:\s*(?:đồng|vnđ|vnd))?", clean_str(s), flags=re.I)
    if not m:
        return None
    num = m.group(1).replace(",", ".")
    has_unit = "dong" in norm(s)
    return f"{num} đồng" if has_unit else num


def extract_digits_code(s: str | None, length_range: tuple[int, int] = (8, 15)) -> str | None:
    if not s:
        return None
    m = re.search(r"\d[\d\s.-]{6,}\d", s)
    if not m:
        return None
    raw = re.sub(r"[^\d-]", "", m.group(0)).strip("-")
    digits_only = re.sub(r"\D", "", raw)
    if length_range[0] <= len(digits_only) <= length_range[1]:
        return raw if "-" in raw and len(digits_only) >= 10 else digits_only
    return None


def extract_phone_str(s: str | None) -> str | None:
    if not s:
        return None
    cleaned = re.sub(r"\s+", " ", clean_str(s)).strip(" .,;:-")
    digits = re.sub(r"\D", "", cleaned)
    return cleaned if 7 <= len(digits) <= 15 else None


def extract_email(s: str | None) -> str | None:
    if not s:
        return None
    m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}\b", s.replace(" ", ""))
    return m.group(0).lower() if m else None


def extract_website(s: str | None) -> str | None:
    if not s:
        return None
    m = re.search(r"(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}\b", s.replace(" ", ""))
    return m.group(0).lower() if m else None


ISSUERS = [
    "Cục Cảnh sát quản lý hành chính về trật tự xã hội",
    "Cục Cảnh sát đăng ký quản lý cư trú và dữ liệu quốc gia về dân cư",
    "Bộ Công an",
    "Cục Quản lý xuất nhập cảnh",
]


def format_issuer(s: str | None) -> str | None:
    if not s:
        return None
    cleaned = re.sub(r"\b(Tp|TP)\.(\S)", r"\1. \2", clean_str(s))
    best = max(ISSUERS, key=lambda c: SequenceMatcher(None, norm(cleaned), norm(c)).ratio())
    if SequenceMatcher(None, norm(cleaned), norm(best)).ratio() >= 0.80:
        return best
    return fix_words(cleaned, "admin")


def normalize_id_doc_type(raw_type: str | None, id_number: str | None) -> str | None:
    k = norm(raw_type).replace(" ", "")
    if "cancuoc" in k or "cccd" in k or "dinhdanh" in k:
        return "Căn cước công dân"
    if "chungminh" in k or "cmnd" in k:
        return "Chứng minh nhân dân"
    if "hochieu" in k:
        return "Hộ chiếu"
    if raw_type and clean_str(raw_type):
        return fix_words(clean_str(raw_type), "admin")
    digits = re.sub(r"\D", "", id_number or "")
    if len(digits) == 12:
        return "Căn cước công dân"
    if len(digits) == 9:
        return "Chứng minh nhân dân"
    return None


# ----------------------------------------------------------------- trích xuất thông tin người & bảng
def extract_fields_list(lines: list[str]) -> list[tuple[str, str | None, int]]:
    out: list[tuple[str, str | None, int]] = []
    for idx, line in enumerate(lines):
        field, val = parse_labeled_line(line)
        if field is not None:
            out.append((field, val, idx))
    return out


def first_field(fs: list[tuple[str, str | None, int]], name: str) -> str | None:
    return next((v for f, v, _ in fs if f == name and v), None)


def find_section_spans(lines: list[str]) -> list[tuple[str, int, int]]:
    """Xác định phạm vi dòng của mục Chủ sở hữu/Thành viên (4) và Người đại diện theo pháp luật (5)."""
    heads: list[tuple[int, int, str]] = []
    last_num = 0
    for idx, line in enumerate(lines):
        m = SECTION_RE.match(line)
        if not m:
            continue
        sec_no = int(m.group(1))
        if sec_no > last_num and sec_no <= 12:
            heads.append((idx, sec_no, norm(line)))
            last_num = sec_no

    spans: list[tuple[str, int, int]] = []
    for j, (line_idx, _, head_norm) in enumerate(heads):
        end_idx = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
        if "dai dien" in head_norm:
            spans.append(("nguoi_dai_dien", line_idx, end_idx))
        elif any(k in head_norm for k in ("chu so huu", "thanh vien", "co dong", "chu doanh nghiep")):
            spans.append(("chu_so_huu", line_idx, end_idx))
    return spans


def group_people_in_span(
    fs: list[tuple[str, str | None, int]],
    lo: int,
    hi: int,
) -> list[dict[str, str]]:
    people: list[dict[str, str]] = []
    for field, val, idx in fs:
        if not (lo <= idx < hi):
            continue
        if field == "ho_ten":
            people.append({})
        if people and val and field not in people[-1]:
            people[-1][field] = val
    return [p for p in people if p.get("ho_ten")]


def build_person_dict(raw_p: dict[str, str], is_representative: bool) -> dict[str, Any]:
    raw_name = re.sub(r"^(ông|bà)\s+", "", clean_str(raw_p.get("ho_ten")), flags=re.I)
    id_num = extract_digits_code(raw_p.get("so_giay_to"), (7, 15))
    doc_type = normalize_id_doc_type(raw_p.get("loai_giay_to"), id_num)
    base: dict[str, Any] = {
        "ho_ten": upper_if_mostly(raw_name),
        "gioi_tinh": fix_words(raw_p.get("gioi_tinh"), "admin"),
        "ngay_sinh": to_date_dmy(raw_p.get("ngay_sinh")),
        "dan_toc": fix_words(raw_p.get("dan_toc"), "admin"),
        "quoc_tich": fix_words(raw_p.get("quoc_tich"), "admin"),
        "loai_giay_to": doc_type,
        "so_giay_to_(CMND/CCCD)": id_num,
        "ngay_cap": to_date_dmy(raw_p.get("ngay_cap")),
        "noi_cap": format_issuer(raw_p.get("noi_cap")),
        "dia_chi_thuong_tru": format_place(raw_p.get("thuong_tru")),
        "dia_chi_lien_lac": format_place(raw_p.get("lien_lac")),
    }
    if is_representative:
        base["chuc_danh"] = fix_words(raw_p.get("chuc_danh"), "admin")
    else:
        base["phan_von_gop"] = raw_p.get("phan_von")
        base["ty_le"] = raw_p.get("ty_le")
        base["ghi_chu"] = raw_p.get("ghi_chu")
    return base


MONEY_SUB_RE = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d{3}){2,})(?!\d)")
PCT_SUB_RE = re.compile(r"^\D*(\d{1,3}(?:[,.]\d{1,4})?\s*%?)\D*$")
ID_SUB_RE = re.compile(r"(?<!\d)(\d{8,13})(?!\d)")
STT_CELL_RE = re.compile(r"^\W*(\d{1,3})\W*$")
ADDR_HINT_RE = re.compile(r"\b(xa|phuong|huyen|quan|tinh|thanh pho|thon|ap|khu pho|duong|viet nam)\b")
NATIONS_MAP = {
    norm(n): n
    for n in (
        "Việt Nam", "Trung Quốc", "Hàn Quốc", "Nhật Bản", "Đài Loan",
        "Singapore", "Hoa Kỳ", "Mỹ", "Pháp", "Đức", "Anh", "Úc",
    )
}


def _clean_person_name(raw_cell: str) -> str:
    """Làm sạch tên thành viên/cá nhân: bỏ số STT hoặc chữ số rác đơn lẻ lọt vào giữa họ tên."""
    name = re.sub(r"^\d+\s+", "", raw_cell).strip()
    name = re.sub(r"\s+\d+\s+", " ", name)
    name = re.sub(r"\s+\d+$", "", name)
    return re.sub(r"\s+", " ", name).strip(" ,.;:-")


def _clean_member_note(raw_note: str) -> str | None:
    """Lọc nhiễu hoa văn nền ở cột 'Ghi chú' (thường bị đọc nhầm thành 1 từ thường ngắn như 'ban', 'z')."""
    note = raw_note.strip(" ,.;:-")
    if not note:
        return None
    if len(note) <= 4 and note.islower() and not any(ch.isdigit() for ch in note):
        return None
    return note


def _parse_single_member_row(
    cells_clean: list[str],
    col_map: dict[str, int],
) -> tuple[bool, dict[str, Any]]:
    """Phân tích 1 hàng của bảng thành viên; kết hợp vị trí cột theo tiêu đề và nhận dạng mẫu nội dung
    (chịu được nhiễu ký tự thừa ở ô số tiền như '27.000.000.000 z' hoặc mất số STT).
    Trả về (has_explicit_stt, member_dict).
    """
    has_stt = False
    i_stt = col_map.get("stt", 0)
    if i_stt < len(cells_clean) and STT_CELL_RE.match(cells_clean[i_stt]):
        has_stt = True

    item: dict[str, Any] = {}

    # 1. Ưu tiên đọc theo cột đã xác định từ dòng tiêu đề bảng (nếu có)
    def cell_at(key: str) -> str:
        idx = col_map.get(key, -1)
        return cells_clean[idx] if 0 <= idx < len(cells_clean) else ""

    if "von" in col_map:
        m_von = MONEY_SUB_RE.search(cell_at("von").replace(" ", ""))
        if m_von:
            item["phan_von_gop"] = m_von.group(1)
    if "ty_le" in col_map:
        c_tl = cell_at("ty_le").strip()
        m_tl = PCT_SUB_RE.match(c_tl)
        if m_tl and not MONEY_SUB_RE.search(c_tl):
            val_num = float(m_tl.group(1).rstrip("% ").replace(",", "."))
            if val_num <= 100.0:
                item["ty_le"] = m_tl.group(1).strip()
    if "giay_to" in col_map:
        m_id = ID_SUB_RE.search(cell_at("giay_to").replace(" ", ""))
        if m_id:
            item["so_giay_to_(CMND/CCCD)"] = m_id.group(1)
    if "ten" in col_map:
        c_ten = _clean_person_name(cell_at("ten"))
        if c_ten and not re.search(r"\d{3,}", c_ten):
            item["ho_ten"] = upper_if_mostly(c_ten)
    if "dia_chi" in col_map:
        c_dc = cell_at("dia_chi")
        if c_dc:
            item["dia_chi_thuong_tru"] = format_place(c_dc)
    if "ghi_chu" in col_map:
        c_gc = _clean_member_note(cell_at("ghi_chu"))
        if c_gc:
            item["ghi_chu"] = c_gc

    # 2. Quét bù các ô còn lại phòng khi bảng bị lệch cột hoặc không có dòng tiêu đề (trang 2 nối tiếp)
    used_indices = {i_stt} if has_stt else set()
    for ci, cell in enumerate(cells_clean):
        if not cell or ci in used_indices:
            continue
        compact = cell.replace(" ", "")
        m_money = MONEY_SUB_RE.search(compact)
        if m_money and not item.get("phan_von_gop"):
            item["phan_von_gop"] = m_money.group(1)
            continue
        m_id = ID_SUB_RE.search(compact)
        if m_id and "." not in compact and "," not in compact and not item.get("so_giay_to_(CMND/CCCD)"):
            item["so_giay_to_(CMND/CCCD)"] = m_id.group(1)
            continue
        m_pct = PCT_SUB_RE.match(cell.strip())
        if m_pct and not m_money and not item.get("ty_le"):
            try:
                v_f = float(m_pct.group(1).rstrip("% ").replace(",", "."))
                if 0 < v_f <= 100.0 and ("," in cell or "%" in cell or "." in cell or ci >= 3):
                    item["ty_le"] = m_pct.group(1).strip()
                    continue
            except ValueError:
                pass
        if norm(cell) in NATIONS_MAP and not item.get("quoc_tich"):
            item["quoc_tich"] = NATIONS_MAP[norm(cell)]
        elif (ADDR_HINT_RE.search(norm(cell)) or ("/" in cell and re.search(r"\d", cell))) and not item.get("dia_chi_thuong_tru"):
            item["dia_chi_thuong_tru"] = format_place(cell)
        elif not item.get("ho_ten") and not re.search(r"\d{2,}", cell) and len(cell) >= 3:
            clean_name = _clean_person_name(cell)
            if clean_name:
                item["ho_ten"] = upper_if_mostly(clean_name)
        elif (
            ci == col_map.get("ghi_chu", -1)
            and not item.get("ghi_chu")
            and not m_money
        ):
            c_gc = _clean_member_note(cell)
            if c_gc:
                item["ghi_chu"] = c_gc

    return has_stt, item


def _detect_member_columns(header_row: list[str]) -> dict[str, int]:
    col_map: dict[str, int] = {}
    for idx, raw_c in enumerate(header_row):
        h = norm(raw_c)
        if not h:
            continue
        if h == "stt" or h.startswith("stt "):
            col_map.setdefault("stt", idx)
        elif any(k in h for k in ("ten thanh vien", "ten co dong", "ho va ten", "ho ten")):
            col_map.setdefault("ten", idx)
        elif any(k in h for k in ("ho khau", "thuong tru", "dia chi")):
            col_map.setdefault("dia_chi", idx)
        elif any(k in h for k in ("phan von", "von gop", "gia tri")):
            col_map.setdefault("von", idx)
        elif "ty le" in h or "%" in raw_c:
            col_map.setdefault("ty_le", idx)
        elif any(k in h for k in ("cmnd", "cccd", "chung thuc", "giay to", "msdn", "quyet dinh")):
            col_map.setdefault("giay_to", idx)
        elif "ghi chu" in h:
            col_map.setdefault("ghi_chu", idx)
    return col_map


def parse_member_tables(tables: list[list[list[str]]]) -> list[dict[str, Any]]:
    """Đọc bảng Danh sách thành viên góp vốn / cổ đông sáng lập -> list chu_so_huu."""
    members: list[dict[str, Any]] = []
    continuing = False
    last_col_map: dict[str, int] = {}
    header_mentions_cmnd = False
    header_mentions_cccd = False

    for table in tables:
        if not table:
            continue
        header_norm = norm(" ".join(table[0]))
        if "nganh" in header_norm and "thanh vien" not in header_norm:
            continuing = False
            continue

        if any(k in header_norm for k in ("thanh vien", "co dong", "phan von", "von gop", "ho khau")):
            last_col_map = _detect_member_columns(table[0])
            header_mentions_cmnd = "cmnd" in header_norm or "chung minh" in header_norm
            header_mentions_cccd = "cccd" in header_norm or "can cuoc" in header_norm
            data_rows = table[1:]
            continuing = True
        elif continuing:
            # Phần bảng nối tiếp sang trang 2 (không lặp lại dòng tiêu đề)
            data_rows = table
        else:
            continuing = False
            continue

        for row in data_rows:
            cells_clean = [clean_str(c) for c in row]
            if not any(cells_clean):
                continue
            has_stt, row_item = _parse_single_member_row(cells_clean, last_col_map)

            # Kiểm tra xem hàng này là một thành viên mới hay chỉ là mảnh văn bản bị ngắt trang của hàng trước
            has_own_identity = bool(
                has_stt
                or row_item.get("phan_von_gop")
                or row_item.get("ty_le")
                or row_item.get("so_giay_to_(CMND/CCCD)")
                or (row_item.get("ho_ten") and (not members or members[-1].get("ho_ten")))
            )

            if not has_own_identity:
                # Chỉ nối địa chỉ bị ngắt trang vào thành viên liền trước
                if members and row_item.get("dia_chi_thuong_tru"):
                    prev_addr = members[-1].get("dia_chi_thuong_tru") or ""
                    members[-1]["dia_chi_thuong_tru"] = format_place(
                        f"{prev_addr}, {row_item['dia_chi_thuong_tru']}".strip(", ")
                    )
                continue

            if not (row_item.get("ho_ten") or row_item.get("phan_von_gop") or row_item.get("so_giay_to_(CMND/CCCD)")):
                continue

            id_val = row_item.get("so_giay_to_(CMND/CCCD)")
            if id_val and not row_item.get("loai_giay_to"):
                if len(id_val) == 12 or header_mentions_cccd:
                    row_item["loai_giay_to"] = (
                        "Căn cước công dân" if len(id_val) == 12 else normalize_id_doc_type(None, id_val)
                    )
                elif len(id_val) == 9 or header_mentions_cmnd:
                    row_item["loai_giay_to"] = "Chứng minh nhân dân"
            members.append(row_item)

    return members


def parse_main_business_line(lines: list[str], tables: list[list[list[str]]]) -> dict[str, str | None]:
    """Trích ngành nghề kinh doanh chính từ bảng ngành nghề hoặc mục văn bản (cho Hộ kinh doanh)."""
    rows_found: list[tuple[bool, str, str | None]] = []
    for table in tables:
        if not table:
            continue
        head = [norm(c) for c in table[0]]
        if not any("nganh" in h for h in head):
            continue
        i_ten = next((i for i, h in enumerate(head) if "ten" in h or "nganh" in h), min(1, len(head) - 1))
        i_ma = next((i for i, h in enumerate(head) if h.startswith("ma") or "ma nganh" in h), None)
        for row in table[1:]:
            cells = [clean_str(c) for c in row]
            if not any(cells):
                continue
            ten = cells[i_ten] if i_ten < len(cells) else ""
            code_raw = cells[i_ma] if (i_ma is not None and i_ma < len(cells)) else " ".join(cells)
            joined_norm = norm(" ".join(cells))
            is_main = bool(re.search(r"\bchinh\b", joined_norm))
            m_code = re.search(r"\b(\d{4,5})\b", code_raw)
            ten_clean = re.sub(r"\s*\(\s*ch[íi]nh\s*\)\s*", "", ten, flags=re.I).strip(" -;:.,")
            if ten_clean or m_code:
                rows_found.append((is_main, ten_clean, m_code.group(1) if m_code else None))

    if not rows_found:
        start = next(
            (i for i, l in enumerate(lines) if SECTION_RE.match(l) and "nganh" in norm(l)),
            None,
        )
        if start is not None:
            first_tail = lines[start].partition(":")[2].strip()
            seg_lines = ([first_tail] if first_tail else []) + lines[start + 1 :]
            for idx, l in enumerate(seg_lines):
                if idx > 0 and (SECTION_RE.match(l) or is_labeled_line(l)):
                    break
                if l.strip() and not norm(l).startswith("chi tiet"):
                    is_main = bool(re.search(r"\(\s*chinh\s*\)", norm(l)))
                    m_code = re.search(r"\b(\d{4,5})\b", l)
                    ten_clean = re.sub(r"\(\s*ch[íi]nh\s*\)|\(\s*\d{4,5}\s*\)", "", l, flags=re.I).strip(" -;:.,")
                    rows_found.append((is_main, ten_clean, m_code.group(1) if m_code else None))

    if not rows_found:
        return {"ten": None, "ma_nganh": None}

    chosen = [r for r in rows_found if r[0]][:1] or rows_found
    names = [fix_words(r[1], "company") or r[1] for r in chosen if r[1]]
    codes = [r[2] for r in chosen if r[2]]
    return {
        "ten": "; ".join(names) if names else None,
        "ma_nganh": "; ".join(codes) if codes else None,
    }


# ----------------------------------------------------------------- trích xuất Doanh nghiệp & Hộ kinh doanh
AGENCIES_SO = {
    "so ke hoach va dau tu": "Sở Kế hoạch và Đầu tư",
    "so tai chinh": "Sở Tài chính",
}
AGENCIES_PHONG = {
    "phong dang ky kinh doanh": "Phòng Đăng ký kinh doanh",
    "phong tai chinh ke hoach": "Phòng Tài chính - Kế hoạch",
}


def _diacritic_count(s: str) -> int:
    return sum(
        1
        for ch in unicodedata.normalize("NFD", s)
        if unicodedata.category(ch) == "Mn" or ch in "đĐ"
    )


def _reconcile_company_spacing(ten_cong_ty: dict[str, str | None]) -> dict[str, str | None]:
    """Nếu tên tiếng Việt bị dính 2 từ viết hoa liền nhau (vd 'MINHHOANG') trong khi tên tiếng Anh /
    tên viết tắt trên cùng giấy có dạng tách rời ('MINH HOANG'), tự tách khoảng trắng tương ứng.
    """
    vn = ten_cong_ty.get("tieng_viet")
    ref = " ".join(filter(None, [ten_cong_ty.get("tieng_nuoc_ngoai"), ten_cong_ty.get("viet_tat")]))
    if not vn or not ref:
        return ten_cong_ty
    ref_words = [norm(w) for w in ref.split() if w.isalpha()]
    ref_bigrams = {
        f"{a}{b}": f"{a.upper()} {b.upper()}"
        for a, b in zip(ref_words, ref_words[1:])
        if len(a) >= 2 and len(b) >= 2
    }
    fixed_tokens: list[str] = []
    for tok in vn.split():
        n_tok = norm(tok)
        if tok.isalpha() and n_tok == tok.lower() and n_tok in ref_bigrams:
            fixed_tokens.append(ref_bigrams[n_tok])
        else:
            fixed_tokens.append(tok)
    return {**ten_cong_ty, "tieng_viet": " ".join(fixed_tokens)}


def _reconcile_same_people(
    owners: list[dict[str, Any]],
    reps: list[dict[str, Any]],
) -> None:
    """Khi cùng một người (trùng số CMND/CCCD và cùng họ tên không dấu) xuất hiện ở cả bảng thành viên
    và mục người đại diện, đồng bộ bản họ tên có đầy đủ dấu tiếng Việt nhất.
    """
    all_people = owners + reps
    best_name: dict[tuple[str, str], str] = {}
    for p in all_people:
        id_no = p.get("so_giay_to_(CMND/CCCD)")
        name = p.get("ho_ten")
        if not id_no or not name:
            continue
        key = (str(id_no), norm(name))
        prev = best_name.get(key)
        if prev is None or _diacritic_count(name) > _diacritic_count(prev):
            best_name[key] = name
    for p in all_people:
        id_no = p.get("so_giay_to_(CMND/CCCD)")
        name = p.get("ho_ten")
        if id_no and name:
            p["ho_ten"] = best_name.get((str(id_no), norm(name)), name)


def extract_doanh_nghiep(lines: list[str], tables: list[list[list[str]]], signer_names: set[str]) -> dict[str, Any]:
    fs = extract_fields_list(lines)
    norm_lines = [norm(l) for l in lines]
    title_idx = next(
        (i for i, l in enumerate(norm_lines) if "giay chung nhan dang ky doanh nghiep" in l or l.startswith("giay chung nhan dang ky")),
        None,
    )

    head_end = (title_idx + 2) if title_idx is not None else min(8, len(lines))
    head_norms = norm_lines[:head_end]
    head_raws = lines[:head_end]

    so = next(
        (label for ln in head_norms for key, label in AGENCIES_SO.items() if key in ln),
        None,
    )
    phong = next(
        (label for ln in head_norms for key, label in AGENCIES_PHONG.items() if key in ln),
        None,
    )
    tinh_thanh: str | None = None
    for ln, raw in zip(head_norms, head_raws):
        if "viet nam" in ln or "doc lap" in ln:
            continue
        m_prov = re.search(r"\b(thanh pho|tinh)\s+(.+)$", ln)
        if m_prov:
            _, pos = norm_map(raw)
            prov_raw = raw[pos[m_prov.start(2)] :].strip(" ,.-")
            prov_fixed = fix_words(
                prov_raw.lower() if upper_if_mostly(prov_raw) == prov_raw.upper() else prov_raw,
                "admin",
            )
            if prov_fixed:
                tinh_thanh = prov_fixed[:1].upper() + prov_fixed[1:]
            break

    # Đăng ký lần đầu & đăng ký thay đổi
    lan_dau_raw = first_field(fs, "lan_dau") or next(
        (raw for ln, raw in zip(norm_lines, lines) if "dang ky lan dau" in ln),
        None,
    )
    thay_doi_raw = first_field(fs, "thay_doi") or next(
        (raw.split("thứ", 1)[-1] if "thứ" in raw.lower() else raw for ln, raw in zip(norm_lines, lines) if "dang ky thay doi" in ln),
        None,
    )
    m_lan = re.search(r"\b(\d{1,2})\b", thay_doi_raw or "")
    ngay_thay_doi = to_date_dmy(thay_doi_raw)

    # Vốn điều lệ
    von_raw = first_field(fs, "von")
    if not format_capital_str(von_raw):
        for i, ln in enumerate(norm_lines):
            if "von dieu le" in ln:
                von_raw = lines[i]
                if not format_capital_str(von_raw) and i + 1 < len(lines):
                    von_raw = lines[i + 1]
                break

    # Địa chỉ trụ sở chính
    dia_chi_tru_so: str | None = None
    for i, raw in enumerate(lines):
        if SECTION_RE.match(raw) and "dia chi tru so" in norm(raw):
            tail_same = raw.partition(":")[2].strip()
            parts = [tail_same] if tail_same else []
            for nxt in lines[i + 1 :]:
                if is_labeled_line(nxt) or SECTION_RE.match(nxt):
                    break
                parts.append(nxt)
            dia_chi_tru_so = format_place(" ".join(parts))
            break

    # Chủ sở hữu / Thành viên góp vốn & Người đại diện theo pháp luật
    owners: list[dict[str, Any]] = []
    reps: list[dict[str, Any]] = []
    spans = find_section_spans(lines)
    for span_kind, lo, hi in spans:
        is_rep = span_kind == "nguoi_dai_dien"
        grouped = [build_person_dict(p, is_rep) for p in group_people_in_span(fs, lo, hi)]
        if is_rep:
            reps.extend(grouped)
        else:
            owners.extend(grouped)

    # Trang lẻ tiếp nối (như IMG_0738.jpg chạy độc lập: không có tiêu đề mục '5. Người đại diện...' nhưng có thông tin người + chức danh)
    if not spans:
        unheaded = group_people_in_span(fs, 0, len(lines))
        for p in unheaded:
            if p.get("chuc_danh") or title_idx is None:
                reps.append(build_person_dict(p, True))
            else:
                owners.append(build_person_dict(p, False))

    owners.extend(parse_member_tables(tables))

    # Lọc bỏ người trùng tên người ký hoặc chỉ có tên không có bất kỳ thông tin nào khác
    def keep_valid_people(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for person in items:
            p_name = norm(person.get("ho_ten"))
            if not p_name or p_name in signer_names:
                continue
            has_detail = any(
                v is not None and v != ""
                for k, v in person.items()
                if k not in ("ho_ten", "chuc_danh")
            )
            if not has_detail:
                continue
            dedup_key = f"{p_name}|{person.get('so_giay_to_(CMND/CCCD)') or ''}"
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                kept.append(person)
        return kept

    valid_owners = keep_valid_people(owners)
    valid_reps = keep_valid_people(reps)
    _reconcile_same_people(valid_owners, valid_reps)
    ten_cty = _reconcile_company_spacing({
        "tieng_viet": fix_words(upper_if_mostly(first_field(fs, "ten_vn")), "company"),
        "tieng_nuoc_ngoai": clean_ascii_company(first_field(fs, "ten_nn")),
        "viet_tat": clean_ascii_company(first_field(fs, "ten_vt")),
    })

    return {
        "loai_giay_to": "Giấy chứng nhận đăng ký doanh nghiệp",
        "co_quan_cap": {
            "so": so,
            "phong": phong,
            "tinh_thanh": tinh_thanh,
        },
        "ma_so_doanh_nghiep": extract_digits_code(first_field(fs, "ma_so"), (9, 14)),
        "dang_ky_lan_dau": to_date_dmy(lan_dau_raw),
        "dang_ky_thay_doi": {
            "lan_thu": m_lan.group(1) if (m_lan and ngay_thay_doi) else None,
            "ngay": ngay_thay_doi,
        },
        "ten_cong_ty": ten_cty,
        "tru_so_chinh": {
            "dia_chi": dia_chi_tru_so,
            "dien_thoai": extract_phone_str(first_field(fs, "dien_thoai")),
            "fax": extract_phone_str(first_field(fs, "fax")),
            "email": extract_email(first_field(fs, "email")),
            "website": extract_website(first_field(fs, "website")),
        },
        "von_dieu_le": format_capital_str(von_raw),
        "chu_so_huu": valid_owners,
        "nguoi_dai_dien": valid_reps,
    }


def _section_text(lines: list[str], *keywords: str) -> str | None:
    for idx, line in enumerate(lines):
        if SECTION_RE.match(line) and any(k in norm(line) for k in keywords):
            first_part = line.partition(":")[2].strip()
            parts = [first_part] if first_part else []
            for nxt in lines[idx + 1 :]:
                if is_labeled_line(nxt) or SECTION_RE.match(nxt):
                    break
                parts.append(nxt)
            return " ".join(p for p in parts if p) or None
    return None


def extract_ho_kinh_doanh(lines: list[str], tables: list[list[list[str]]], signer_names: set[str]) -> dict[str, Any]:
    fs = extract_fields_list(lines)
    norm_lines = [norm(l) for l in lines]
    title_idx = next(
        (i for i, l in enumerate(norm_lines) if "giay chung nhan dang ky ho kinh doanh" in l),
        min(6, len(lines) - 1),
    )

    ubnd: str | None = None
    phong: str | None = None
    for ln, raw in zip(norm_lines[: max(0, title_idx) + 1], lines[: max(0, title_idx) + 1]):
        if "viet nam" in ln or "doc lap" in ln:
            continue
        _, pos = norm_map(raw)
        m_u = re.search(r"\b(uy ban nhan dan|ubnd)\b", ln)
        m_p = re.search(r"\bphong\b", ln)
        if m_u and not ubnd:
            end_u = pos[m_p.start()] if (m_p and m_p.start() > m_u.start()) else None
            ubnd = fix_words(raw[pos[m_u.start()] : end_u].strip(" ,.-"), "admin")
        if m_p and not phong:
            phong = fix_words(raw[pos[m_p.start()] :].strip(" ,.-"), "admin")

    def extract_hkd_code(s: str | None) -> str | None:
        if not s:
            return None
        m = re.search(r"[0-9A-Z][0-9A-Z\s-]{7,}[0-9]", s.upper())
        return re.sub(r"\s+", "", m.group(0)) if m else None

    ma_hkd = extract_hkd_code(first_field(fs, "ma_so_hkd"))
    so_dk = extract_hkd_code(first_field(fs, "so_dk_hkd"))
    if not so_dk:
        for ln, raw in zip(norm_lines[: max(0, title_idx) + 3], lines[: max(0, title_idx) + 3]):
            if re.match(r"^so\s*[:;]", ln):
                so_dk = extract_hkd_code(raw.partition(":")[2] or raw.partition(";")[2])
                if so_dk:
                    break
    if ma_hkd and so_dk and ma_hkd == so_dk:
        # Không chép trùng một mã sang cả hai trường
        so_dk = None

    lan_dau_raw = first_field(fs, "lan_dau") or next(
        (raw for ln, raw in zip(norm_lines, lines) if "dang ky lan dau" in ln),
        None,
    )
    thay_doi_raw = first_field(fs, "thay_doi") or next(
        (raw.split("thứ", 1)[-1] if "thứ" in raw.lower() else raw for ln, raw in zip(norm_lines, lines) if "dang ky thay doi" in ln),
        None,
    )
    m_lan = re.search(r"\b(\d{1,2})\b", thay_doi_raw or "")
    ngay_td = to_date_dmy(thay_doi_raw)

    ten_hkd_raw = first_field(fs, "ten_hkd") or _section_text(lines, "ten ho kinh doanh")
    ten_hkd = fix_words(upper_if_mostly(ten_hkd_raw), "company") if ten_hkd_raw else None
    if ten_hkd:
        ten_hkd = re.sub(r"^H\S{0,2}\s+KINH\s+DOANH\b", "HỘ KINH DOANH", ten_hkd, flags=re.I)

    owner_lo = next(
        (i for i, ln in enumerate(norm_lines) if SECTION_RE.match(lines[i]) and ("chu ho" in ln or "dai dien ho" in ln)),
        0,
    )
    owner_hi = next(
        (i for i in range(owner_lo + 1, len(lines)) if SECTION_RE.match(lines[i])),
        len(lines),
    )
    owners_raw = group_people_in_span(fs, owner_lo, owner_hi)
    chu_ho = build_person_dict(owners_raw[0], True) if owners_raw else {}
    chu_ho.pop("chuc_danh", None)
    if chu_ho.get("ho_ten") and norm(chu_ho["ho_ten"]) in signer_names:
        chu_ho["ho_ten"] = None

    von_kd = first_field(fs, "von_kd") or _section_text(lines, "von kinh doanh")
    dia_chi_kd = first_field(fs, "dia_diem") or _section_text(lines, "dia diem", "dia chi")

    return {
        "loai_giay_to": "Giấy chứng nhận đăng ký hộ kinh doanh",
        "co_quan_cap": {"ubnd": ubnd, "phong": phong},
        "ma_so_ho_kinh_doanh": ma_hkd,
        "so_dang_ky": so_dk,
        "dang_ky_lan_dau": to_date_dmy(lan_dau_raw),
        "dang_ky_thay_doi": {
            "lan_thu": m_lan.group(1) if (m_lan and ngay_td) else None,
            "ngay": ngay_td,
        },
        "ten_ho_kinh_doanh": ten_hkd,
        "dia_diem_kinh_doanh": {
            "dia_chi": format_place(dia_chi_kd),
            "dien_thoai": extract_phone_str(first_field(fs, "dien_thoai")),
            "fax": extract_phone_str(first_field(fs, "fax")),
            "email": extract_email(first_field(fs, "email")),
            "website": extract_website(first_field(fs, "website")),
        },
        "nganh_nghe_chinh": parse_main_business_line(lines, tables),
        "von_kinh_doanh": format_capital_str(von_kd),
        "chu_ho": chu_ho,
    }


def detect_certificate_kind(lines: list[str]) -> str:
    head = " ".join(norm(l) for l in lines[:20])
    if any(k in head for k in ("dang ky ho kinh doanh", "ten ho kinh doanh", "ma so ho kinh doanh", "chu ho kinh doanh")):
        return "ho_kinh_doanh"
    return "doanh_nghiep"


def conform_to_template(data: Any, template: Any) -> Any:
    """Đảm bảo output khớp tuyệt đối cấu trúc khóa của json/<loại>.json."""
    if isinstance(template, dict):
        src = data if isinstance(data, dict) else {}
        return {k: conform_to_template(src.get(k), v) for k, v in template.items()}
    if isinstance(template, list):
        if not isinstance(data, list):
            return []
        if template and isinstance(template[0], dict):
            return [conform_to_template(item, template[0]) for item in data]
        return data
    return data


def extract_from_pages(
    pages: list[PageOCRResult],
    templates: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Gộp kết quả VietOCR của mọi trang thuộc cùng một giấy -> (text_gộp, dict_JSON)."""
    tpls = templates or load_templates()
    body_lines_all: list[str] = []
    all_tables: list[list[list[str]]] = []
    signer_names: set[str] = set()
    formatted_pages_txt: list[str] = []

    for idx, page in enumerate(pages, 1):
        header = f"===== Trang {idx} ({page.page_name}) =====" if len(pages) > 1 else ""
        page_txt = "\n".join(page.lines)
        formatted_pages_txt.append(f"{header}\n{page_txt}".strip() if header else page_txt)

        non_table_lines = [l for l in page.lines if not l.lstrip().startswith("|")]
        trimmed_lines, signer = strip_page_signature(non_table_lines)
        if signer:
            s_norm = norm(signer)
            if s_norm and len(s_norm.split()) >= 2:
                signer_names.add(s_norm)
                logger.info(f"Phát hiện người ký cuối trang {page.page_name}: {signer!r}")
        body_lines_all.extend(trimmed_lines)
        all_tables.extend(page.tables)

    joined_lines = join_wrapped_lines(body_lines_all)
    kind = detect_certificate_kind(joined_lines)
    if kind == "ho_kinh_doanh":
        raw_result = extract_ho_kinh_doanh(joined_lines, all_tables, signer_names)
    else:
        raw_result = extract_doanh_nghiep(joined_lines, all_tables, signer_names)

    final_json = conform_to_template(raw_result, copy.deepcopy(tpls[kind]))
    return "\n\n".join(formatted_pages_txt), final_json


class LLMTextExtractor:
    """Tùy chọn kết hợp thêm LLM (vLLM / Ollama / OpenRouter qua OpenAI-compatible API)
    để hậu xử lý văn bản OCR của VietOCR sang JSON khi người dùng bật --extractor llm.
    """

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 120.0) -> None:
        import httpx

        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://127.0.0.1:8007/v1")).rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "EMPTY")
        self.timeout = timeout
        self.http = httpx.Client(trust_env=False, timeout=timeout)
        self.model = model or os.getenv("LLM_MODEL") or self._discover_model()

    def _discover_model(self) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = self.http.get(f"{self.base_url}/models", headers=headers)
        resp.raise_for_status()
        models = resp.json().get("data") or []
        if not models:
            raise RuntimeError(f"Server LLM {self.base_url} không trả về model nào.")
        return str(models[0]["id"])

    def extract(
        self,
        ocr_text: str,
        templates: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        tpls = templates or load_templates()
        kind = detect_certificate_kind(ocr_text.splitlines())
        tpl = copy.deepcopy(tpls[kind])
        system_prompt = (
            "Bạn trích xuất thông tin Giấy phép kinh doanh Việt Nam từ văn bản OCR thành JSON.\n"
            "Quy tắc:\n"
            "- Giữ nguyên tuyệt đối cấu trúc khóa của JSON template, không thêm/đổi khóa.\n"
            "- Trường không có trong văn bản để null (danh sách trống để []). Không suy đoán, không lấy mục chủ sở hữu bù sang người đại diện.\n"
            "- Ngày tháng định dạng dd/mm/yyyy.\n"
            "- Không đưa cán bộ ký cấp giấy ở cuối trang vào chu_so_huu, nguoi_dai_dien hay chu_ho.\n"
            "- Chỉ trả về đúng một JSON object hợp lệ, không markdown."
        )
        user_prompt = (
            f"JSON template:\n{json.dumps(tpl, ensure_ascii=False, indent=2)}\n\n"
            f"Văn bản OCR:\n{ocr_text}"
        )
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = self.http.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": 2500,
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"] or ""
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end < start:
            raise ValueError(f"LLM không trả về JSON hợp lệ: {content[:200]!r}")
        parsed = json.loads(content[start : end + 1])
        return conform_to_template(parsed, tpl)
