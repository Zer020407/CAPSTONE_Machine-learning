"""Huấn luyện + đánh giá SVM: (1) nhị phân, (2) đa lớp 7 loại.

Chạy:  python src/train.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from config import FEATURES, MODEL_DIR, RANDOM_STATE, REPORT_DIR, TEST_SIZE
from preprocess import build_preprocessor, load_data


def plot_confusion(cm, labels, title, path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.title(title)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_task(name, df, target_col, class_names=None, label_encode=False):
    X = df[FEATURES]
    y = df[target_col]
    if label_encode:                                  # LabelEncoder cho nhãn đa lớp
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)
        class_names = list(encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    model = Pipeline([
        ("prep", build_preprocessor()),
        ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced",
                    random_state=RANDOM_STATE)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, target_names=class_names,
                                   zero_division=0)
    print(f"\n===== {name} =====\nAccuracy: {acc:.4f}\n{report}")

    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    plot_confusion(confusion_matrix(y_test, pred), class_names,
                   f"Confusion Matrix - {name}", REPORT_DIR / f"cm_{name}.png")
    (REPORT_DIR / f"report_{name}.txt").write_text(
        f"Accuracy: {acc:.4f}\n\n{report}", encoding="utf-8")
    joblib.dump({"model": model, "classes": class_names},
                MODEL_DIR / f"svm_{name}.joblib")


def main():
    df = load_data()
    print(f"Số mẫu: {len(df)} | Phân bố dx:\n{df['dx'].value_counts()}")
    run_task("binary", df, "binary_label",
             class_names=["Nhóm 0 (nv, df, bkl)", "Nhóm 1 (mel, bcc, akiec, vasc)"])
    run_task("multiclass", df, "diagnosis", label_encode=True)


if __name__ == "__main__":
    main()
