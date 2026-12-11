# Skin Cancer Detection (HAM10000 – SVM)

Capstone Project – Phân loại tổn thương da bằng Machine Learning (SVM) trên metadata HAM10000.

## Mục tiêu
- **Binary classification**: nhóm 1 (mel, bcc, akiec, vasc) vs nhóm 0 (nv, df, bkl) – theo đề bài.
- **Multi-class classification**: 7 loại (nv, mel, bkl, bcc, akiec, vasc, df).
- Đánh giá bằng Accuracy, Confusion Matrix (heatmap), Classification Report.
- Demo giao diện bằng Streamlit.

## Dữ liệu
Dùng `HAM10000_metadata.csv` từ [ISIC – HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
(hoặc Kaggle). Đặt file vào `data/HAM10000_metadata.csv`.
Các cột chính: `dx`, `age`, `sex`, `localization`, `image_id`, `lesion_id`.

## Pipeline
1. Đọc dữ liệu, `dx` → `diagnosis` (theo `DX_DICT`), tạo nhãn nhị phân.
2. Missing value: `SimpleImputer` (median cho `age`, most_frequent cho sex/localization; "unknown" coi là missing).
3. Encode: `LabelEncoder` cho nhãn đa lớp; `OneHotEncoder` cho đặc trưng phân loại (phù hợp SVM hơn label encoding).
4. Chuẩn hoá `StandardScaler`, chia train/test 80/20 (stratify).
5. Huấn luyện `SVC(kernel="rbf", class_weight="balanced")` và đánh giá.

> Dữ liệu mất cân bằng (nv chiếm ~67%) nên dùng `class_weight="balanced"`: accuracy tổng có thể thấp hơn
> nhưng recall các lớp hiếm tốt hơn. Có thể bỏ tham số này trong `src/train.py` để so sánh.

## Cấu trúc
```
├── data/            # HAM10000_metadata.csv (tự tải)
├── src/             # config.py, preprocess.py, train.py
├── models/          # model đã train (.joblib)
├── reports/         # confusion matrix (.png), classification report (.txt)
├── app.py           # Streamlit demo
└── requirements.txt
```

## Chạy
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train.py              # train + sinh báo cáo
streamlit run app.py             # mở demo
```

## Kết quả
(Điền accuracy và nhận xét sau khi chạy: xem `reports/`.)

## Hạn chế
- Chỉ dùng metadata (tuổi, giới tính, vị trí), không dùng ảnh → độ chính xác hạn chế.
- Đây là dự án học tập, **không dùng để chẩn đoán y tế**.

## Hướng mở rộng
CNN trên ảnh thô, API (FastAPI/Flask), ROC-AUC / cross-validation.
