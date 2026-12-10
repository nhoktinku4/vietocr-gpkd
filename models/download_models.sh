#!/usr/bin/env bash
# Tải trọng số VietOCR và Docling Layout Heron về thư mục models/ khi triển khai trên máy mới.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/vietocr" "$ROOT/docling-layout-heron"

echo "=== 1. Tải cấu hình & trọng số VietOCR ==="
cd "$ROOT/vietocr"
for url in \
  https://vocr.vn/data/vietocr/vgg_transformer.pth \
  https://vocr.vn/data/vietocr/vgg_seq2seq.pth \
  https://vocr.vn/data/vietocr/config/base.yml \
  https://vocr.vn/data/vietocr/config/vgg-transformer.yml \
  https://vocr.vn/data/vietocr/config/vgg-seq2seq.yml; do
  wget -nc -q --show-progress "$url" || curl -fLO "$url"
done

echo "=== 2. Tải trọng số Docling Layout Heron ==="
if command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download docling-project/docling-layout-heron --local-dir "$ROOT/docling-layout-heron"
elif python3 -c "import huggingface_hub" >/dev/null 2>&1; then
  python3 -c "from huggingface_hub import snapshot_download; snapshot_download('docling-project/docling-layout-heron', local_dir='$ROOT/docling-layout-heron')"
else
  echo "Chưa có huggingface_hub; hãy chạy 'pip install -r requirements.txt' rồi chạy lại script này."
fi

echo "Hoàn tất tải model vào $ROOT"
