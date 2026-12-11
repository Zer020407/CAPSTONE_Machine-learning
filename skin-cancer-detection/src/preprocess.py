"""Đọc dữ liệu, tiền xử lý, tạo nhãn."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (BINARY_POSITIVE, CATEGORICAL_FEATURES, DATA_PATH, DX_DICT,
                    NUMERIC_FEATURES)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Đọc metadata, thêm cột diagnosis và nhãn nhị phân."""
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy tải HAM10000_metadata.csv từ ISIC/Kaggle "
            "và đặt vào thư mục data/."
        )
    df = pd.read_csv(path)
    df["diagnosis"] = df["dx"].map(DX_DICT)          # dx -> diagnosis
    df["binary_label"] = df["dx"].isin(BINARY_POSITIVE).astype(int)
    # 'unknown' trong sex/localization coi như missing để imputer xử lý
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].replace("unknown", np.nan)
    return df


def build_preprocessor() -> ColumnTransformer:
    """Missing value (SimpleImputer) + chuẩn hoá (StandardScaler) + encode biến phân loại."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
