# VietOCR GPKD — OCR Giấy phép kinh doanh kết hợp đa mô hình (GPU CUDA)

Chương trình trích xuất thông tin **Giấy chứng nhận đăng ký doanh nghiệp** và **Giấy chứng nhận đăng ký hộ kinh doanh** từ ảnh chụp / PDF sang JSON chuẩn (`json/doanh_nghiep.json`, `json/ho_kinh_doanh.json`), mặc định tối ưu chạy trên **GPU NVIDIA CUDA** (~0.7 – 1.2 giây/trang, tốn ~1.5 GB VRAM) và tự động lùi về CPU nếu máy chưa có GPU.

## Kiến trúc tổ hợp mô hình

Vì `VietOCR` là mô hình nhận dạng **từng dòng chữ đơn lẻ**, hệ thống kết hợp 4 mô hình bổ trợ theo từng khâu:

1. **Tiền xử lý tài liệu (`preprocess.py`)**:
   - Phóng to ảnh độ phân giải thấp, khử nền hoa văn bảo mật màu vàng/hồng và quốc huy chìm bằng kênh cực đại `max(B, G, R)`.
   - Cân bằng bóng tối ảnh chụp điện thoại bằng nền hình thái học và tự động xoay thẳng trang (`deskew`).
2. **Phân tích bố cục trang — `Docling Layout Heron` (`RT-DETR`, `layout_models.py`)**:
   - Định vị chính xác khung **Bảng** (`Table`) trên GPU để xử lý theo lưới ô thay vì trộn lẫn các cột.
   - Định vị vùng **Con dấu đỏ / Quốc huy** (`Picture`) để loại bỏ chữ cong nhiễu bên trong con dấu nhưng vẫn giữ chữ in đen nếu bị đóng dấu đè lên.
3. **Phát hiện vùng chữ & Tách lưới ô bảng — `PP-OCRv4 DBNet` (`ONNX Runtime CUDA`, `layout_models.py`)**:
   - Chạy qua `CUDAExecutionProvider` để phát hiện polygon 4 đỉnh xoay nghiêng cho mọi dòng/cụm chữ.
   - Tách đường kẻ ngang/dọc để khôi phục ma trận ô `(hàng, cột)` của bảng thành viên/cổ đông/ngành nghề, tự cắt box tràn qua vạch ngăn cột và quét bù các ô nhỏ 1 chữ số (`STT`).
4. **Nhận dạng chữ tiếng Việt — `VietOCR` + Hậu kiểm ASCII `PP-OCRv4 Rec` (`vietocr_engine.py`)**:
   - Tự tách khung gộp nhiều dòng, cắt sát mực kèm đệm lề trắng chuẩn phân phối huấn luyện của VietOCR, và chia đoạn dòng dài tại khoảng trắng giữa từ để không bị nén ngang quá `576px`.
   - Gom toàn bộ mảnh chữ của thân trang + mọi ô bảng vào một batch lớn trên GPU (`batch_limit=128`, `torch.inference_mode`, `TF32`/`cuDNN benchmark`).
   - Dùng `VietOCR` (`vgg_transformer` mặc định hoặc `vgg_seq2seq`) cho toàn bộ tiếng Việt có dấu, kết hợp `PP-OCRv4 Rec` (`CUDA`) hậu kiểm tên tiếng Anh / tên viết tắt ASCII (`CO.,LTD`, `COMPANY LIMITED`).
5. **Trích xuất JSON nghiệp vụ GPKD (`extractor.py`)**:
   - Tự nhận diện loại giấy (`doanh_nghiep` / `ho_kinh_doanh`), chịu lỗi OCR mất dấu hoặc mất dấu `:`, đọc bảng thành viên góp vốn & ngành nghề chính, tự động lọc bỏ cán bộ ký cấp giấy ở cuối trang và đối chiếu chéo dấu họ tên giữa các trang.
   - Hỗ trợ thêm tùy chọn `--extractor llm` nếu muốn kết hợp với LLM qua OpenAI-compatible API (`vLLM` / `Ollama`).

## Cài đặt & Chạy trên GPU NVIDIA

### Cách 1: Chạy trực tiếp trên máy chủ GPU (Conda / Python)

```bash
# 1. Cài PyTorch CUDA 12.4 và các thư viện (gồm onnxruntime-gpu)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# Lưu ý: nếu máy từng cài onnxruntime bản CPU thì gỡ để tránh đè lên onnxruntime-gpu:
pip uninstall -y onnxruntime && pip install --force-reinstall --no-deps onnxruntime-gpu

# 2. Tải trọng số VietOCR & Docling Layout Heron về models/
bash models/download_models.sh

# 3. Chạy OCR trên GPU (mặc định --device cuda)
python main.py data --pair-pages

# Bỏ qua bước tiền xử lý ảnh (đưa thẳng ảnh/PDF gốc vào model, phù hợp bản scan/PDF đã sạch)
python main.py data --no-preprocess   # (hoặc viết tắt: --no-prep)

# Ghép nhiều ảnh là các trang của cùng 1 giấy phép thành 1 JSON duy nhất
python main.py data/trang_1.jpg data/trang_2.jpg

# Khởi chạy HTTP API trên GPU (cổng 8002)
uvicorn api:app --host 0.0.0.0 --port 8002
```

### Cách 2: Chạy bằng Docker Compose + GPU (`nvidia-container-toolkit`)

```bash
cp .env.example .env
bash models/download_models.sh

# Khởi chạy API service gắn GPU
docker compose up -d --build

# Kiểm tra trạng thái GPU trong container
curl http://localhost:8002/health

# Gọi thử API OCR (1 file hoặc nhiều ảnh trang của cùng 1 GPKD)
curl -F "files=@data/trang_1.jpg" -F "files=@data/trang_2.jpg" http://localhost:8002/ocr
```

## Kết quả đầu ra (`output_flow/`)

Mỗi tài liệu tạo một thư mục con trong `output_flow/<tên_file>/`:
- `extract.json`: JSON trích xuất đúng cấu trúc `json/doanh_nghiep.json` hoặc `json/ho_kinh_doanh.json`.
- `text.txt`: Toàn bộ văn bản OCR theo thứ tự đọc kèm bảng Markdown.
- `*_detected.png`: Ảnh trực quan hóa các khung chữ DBNet (đỏ), khung bảng (xanh lá) và vùng con dấu (cam).
- `output_flow/timing_report.csv`: Báo cáo thời gian xử lý từng file và trung bình mỗi trang.
