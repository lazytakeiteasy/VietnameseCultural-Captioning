# HCC - VietCulturalVQA

Repo này triển khai mô hình **Hierarchical Classification-guided Image Captioning (HCC)** cho ảnh văn hóa Việt Nam. Luồng dự đoán là:

1. **Level 1:** phân loại nhóm văn hóa (category).
2. **Level 2:** phân loại hiện vật/đối tượng (object), có quan hệ phân cấp với category.
3. **Level 3:** sinh caption tiếng Việt, có thể điều kiện hóa bằng category và/hoặc object dự đoán.

Mô hình dùng CLIP làm image encoder, các classification head cho Level 1/2 và Transformer decoder cho caption. Quy trình được tách thành chuẩn bị dữ liệu, huấn luyện phân loại (stage 1), huấn luyện caption (stage 2), đánh giá và suy luận.

## Cấu trúc thư mục

```text
results/
├── data_processed/     Dữ liệu đã chuẩn hóa, taxonomy, tokenizer và báo cáo
├── hcc_clip/           Mã nguồn Python để huấn luyện, đánh giá và suy luận
│   ├── hcc/
│   │   ├── data/       Đọc dữ liệu, taxonomy, caption, dataset và tokenizer
│   │   ├── models/     CLIP backbone, classification heads và caption decoder
│   │   ├── metrics/    Metric phân loại và caption
│   │   ├── engine.py   Vòng lặp huấn luyện/đánh giá
│   │   └── cli_utils.py
│   ├── scripts/
│   └── runs/           Checkpoint đang được chọn để suy luận (xem lưu ý bên dưới)
├── hcc_results/        Bản lưu kết quả thí nghiệm và biểu đồ/báo cáo
└── runs/               Kho checkpoint và kết quả đầy đủ của các thí nghiệm
```

Notebook [`hcc-vietcultural.ipynb`](../hcc-vietcultural.ipynb) mô tả pipeline ban đầu chạy trên Kaggle; các script Python tương ứng nằm trong `hcc_clip/scripts/`.

### Phân biệt hai thư mục `runs`

Hai thư mục `runs` có vai trò khác nhau:

- **`results/runs/` (nằm ngoài `hcc_clip/`) là kho lưu thí nghiệm:** giữ checkpoint của stage 1 và các thí nghiệm stage 2 **A, B, C, D, E**, cùng cấu hình, lịch sử huấn luyện, tokenizer và các kết quả liên quan. Dùng thư mục này để tra cứu hoặc chọn checkpoint của từng thí nghiệm.
- **`results/hcc_clip/runs/` (nằm trong `hcc_clip/`) là vị trí phục vụ chạy:** chỉ đặt checkpoint và tokenizer của mô hình đang được chọn để script suy luận mặc định nạp. Nó không phải kho chứa toàn bộ checkpoint của A-E.

Hiện tại, `hcc_clip/runs/best.pt` và `hcc_clip/runs/tokenizer.model` trùng nội dung với checkpoint/tokenizer của thí nghiệm **E** trong `results/runs/E/`. Muốn chạy mô hình khác, có thể truyền trực tiếp checkpoint từ kho bên ngoài bằng `--ckpt`; không cần chép đè các kết quả thí nghiệm.

`hcc_results/` cũng lưu bộ kết quả A-E và stage 1, kèm `comparison_combined.md` và `stage2_curves.png`. Đây là thư mục kết quả/báo cáo; `runs/` bên ngoài `hcc_clip/` là đường dẫn rõ ràng để truy cập các checkpoint thí nghiệm.

## Nội dung chính

- **`data_processed/`**: `train.jsonl`, `val.jsonl`, `test.jsonl` chứa bản ghi đã xử lý; `taxonomy.json` định nghĩa phân cấp nhãn; `tokenizer.model`/`tokenizer.vocab` dùng cho caption; `reports/` lưu thống kê caption, chất lượng nhãn và kiểm tra split. Đây không phải toàn bộ ảnh gốc; khi huấn luyện/đánh giá cần cung cấp đường dẫn tới dataset ảnh.
- **`hcc_clip/scripts/prepare_data.py`**: đọc annotation và split, tạo taxonomy, caption, tokenizer và các tập dữ liệu đã xử lý.
- **`train_stage1.py`**: huấn luyện CLIP và các head phân loại category/object.
- **`train_stage2.py`**: nạp checkpoint stage 1 rồi huấn luyện decoder caption theo cấu hình thí nghiệm A-E.
- **`evaluate.py`**: đánh giá phân loại hoặc caption trên validation/test.
- **`infer_image.py` / `inference.py`**: chạy dự đoán trên ảnh. `infer_image.py` hiển thị category, object và caption; `inference.py` xuất kết quả dạng JSON.
- **`compare_experiments.py`**: tổng hợp metric các thí nghiệm A-E thành bảng Markdown.

## Chạy suy luận

Mở terminal tại `results/hcc_clip/`. Lệnh sau dùng checkpoint hiện được đặt trong `hcc_clip/runs/`:

```powershell
python scripts\infer_image.py --ckpt runs\best.pt "D:\duong-dan\anh.jpg"
```

Để chạy thẳng checkpoint của một thí nghiệm trong kho lưu bên ngoài, ví dụ E:

```powershell
python scripts\infer_image.py --ckpt ..\runs\E\best.pt "D:\duong-dan\anh.jpg"
```

Tokenizer mặc định được tìm trong cùng thư mục với checkpoint. Vì vậy `runs\best.pt` dùng `hcc_clip/runs/tokenizer.model`, còn `..\runs\E\best.pt` dùng `..\runs\E\tokenizer.model`. Có thể truyền nhiều ảnh hoặc chọn loại caption, ví dụ:

```powershell
python scripts\infer_image.py --ckpt runs\best.pt --caption-types combined,historical "D:\anh-1.jpg" "D:\anh-2.jpg"
```

Checkpoint stage 1 chỉ dự đoán category/object; checkpoint stage 2 mới sinh caption. Khi suy luận, caption được điều kiện hóa bằng nhãn dự đoán, tương ứng với cách sử dụng thực tế.

## Quy trình huấn luyện/đánh giá

Chạy các script từ `results/hcc_clip/`. Cần có dataset ảnh gốc và truyền đúng đường dẫn vào `--root` hoặc `--image-root`. Các bước ở mức tổng quát:

1. `scripts\prepare_data.py` tạo dữ liệu trong `..\data_processed`.
2. `scripts\train_stage1.py` tạo checkpoint phân loại, thường lưu trong `..\runs\stage1`.
3. `scripts\train_stage2.py` dùng checkpoint stage 1 để chạy một thí nghiệm A-E và lưu vào thư mục tương ứng dưới `..\runs`.
4. `scripts\evaluate.py` đánh giá checkpoint; `scripts\compare_experiments.py` tổng hợp kết quả.


