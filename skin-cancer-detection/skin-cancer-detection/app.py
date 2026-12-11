"""Demo Streamlit. Chạy: streamlit run app.py  (cần chạy src/train.py trước)."""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))
from config import MODEL_DIR  # noqa: E402

st.set_page_config(page_title="Skin Cancer Detection", page_icon="🩺")
st.title("🩺 Skin Cancer Detection (demo học tập)")
st.warning("Đây là mô hình SVM học trên metadata HAM10000 (tuổi, giới tính, vị trí tổn thương). "
           "KHÔNG dùng để chẩn đoán y tế thật.")


@st.cache_resource
def load(name):
    return joblib.load(MODEL_DIR / f"svm_{name}.joblib")


try:
    binary, multi = load("binary"), load("multiclass")
except FileNotFoundError:
    st.error("Chưa có model. Hãy chạy `python src/train.py` trước.")
    st.stop()

LOCS = ["abdomen", "acral", "back", "chest", "ear", "face", "foot", "genital",
        "hand", "lower extremity", "neck", "scalp", "trunk", "upper extremity"]

age = st.slider("Tuổi", 0, 100, 45)
sex = st.selectbox("Giới tính", ["male", "female"])
loc = st.selectbox("Vị trí tổn thương", LOCS)

if st.button("Dự đoán"):
    x = pd.DataFrame([{"age": age, "sex": sex, "localization": loc}])

    p_bin = binary["model"].predict_proba(x)[0]
    st.subheader("1. Phân loại nhị phân")
    st.write(f"Nhóm dự đoán: **{binary['classes'][p_bin.argmax()]}** "
             f"(xác suất {p_bin.max():.1%})")

    p_mul = multi["model"].predict_proba(x)[0]
    st.subheader("2. Phân loại 7 loại bệnh")
    st.write(f"Dự đoán: **{multi['classes'][p_mul.argmax()]}**")
    st.bar_chart(pd.Series(p_mul, index=multi["classes"]))
