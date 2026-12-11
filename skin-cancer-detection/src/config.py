"""Cấu hình chung cho dự án."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "HAM10000_metadata.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

# Mapping mã chẩn đoán (dx) -> tên đầy đủ (cột diagnosis)
DX_DICT = {
    "nv": "Melanocytic nevi",
    "mel": "Melanoma",
    "bkl": "Benign keratosis-like lesions",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses",
    "vasc": "Vascular lesions",
    "df": "Dermatofibroma",
}

# Gom nhóm nhị phân THEO ĐÚNG SLIDE ĐỀ BÀI:
#   Label B = 1: mel, bcc, akiec, vasc
#   Label M = 0: nv, df, bkl
# (Nếu giảng viên yêu cầu khác, chỉ cần sửa tập này.)
BINARY_POSITIVE = {"mel", "bcc", "akiec", "vasc"}

NUMERIC_FEATURES = ["age"]
CATEGORICAL_FEATURES = ["sex", "localization"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TEST_SIZE = 0.2
RANDOM_STATE = 42
