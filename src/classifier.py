"""Train, compare, and serve the 4-class clothing type classifier (Fashion-MNIST)."""

import json
import sys
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    CLOTHING_TYPES,
    FASHION_MNIST_PATH,
    FASHION_MNIST_TYPE_MAP,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    ensure_directories,
)
from src.preprocess import preprocess_image

TYPE_MODEL_PATH = MODELS_DIR / "type_classifier.joblib"
CLASSIFIER_METRICS_PATH = RESULTS_DIR / "classifier_metrics.json"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "type_confusion_matrix.png"


def load_fashion_mnist_4class(npz_path: Path = FASHION_MNIST_PATH) -> dict:
    """Load Fashion-MNIST .npz, map 10 classes to 4 types, drop Bag, and split train/val/test."""
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Fashion-MNIST file not found at {npz_path}. Run `python data/download_data.py` first."
        )

    data = np.load(npz_path)
    x_train_full, y_train_full = data["x_train"], data["y_train"]
    x_test_raw, y_test_raw = data["x_test"], data["y_test"]

    def _filter_and_map(images: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        kept_x = []
        kept_y = []
        for img, raw_label in zip(images, labels):
            mapped = FASHION_MNIST_TYPE_MAP.get(int(raw_label))
            if mapped is not None:
                kept_x.append(img.reshape(-1).astype(np.float32) / 255.0)
                kept_y.append(mapped)
        return np.array(kept_x, dtype=np.float32), np.array(kept_y)

    x_tv, y_tv = _filter_and_map(x_train_full, y_train_full)
    x_test, y_test = _filter_and_map(x_test_raw, y_test_raw)

    # Stratified train/val split on training set while keeping official test split untouched
    x_train, x_val, y_train, y_val = train_test_split(
        x_tv,
        y_tv,
        test_size=0.15,
        random_state=RANDOM_SEED,
        stratify=y_tv,
    )
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
    }


def _evaluate_model(model, x_data: np.ndarray, y_true: np.ndarray) -> dict:
    """Compute accuracy, macro F1, per-class F1, and confusion matrix."""
    y_pred = model.predict(x_data)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLOTHING_TYPES, average="macro"))
    report = classification_report(
        y_true, y_pred, labels=CLOTHING_TYPES, output_dict=True, zero_division=0
    )
    per_class_f1 = {label: round(float(report[label]["f1-score"]), 4) for label in CLOTHING_TYPES}
    cm = confusion_matrix(y_true, y_pred, labels=CLOTHING_TYPES)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }


def _save_confusion_matrix_plot(cm: list[list[int]], model_name: str, output_path: Path) -> None:
    """Save a readable heatmap of the 4-class test confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLOTHING_TYPES,
        yticklabels=CLOTHING_TYPES,
    )
    plt.title(f"Clothing Type Confusion Matrix ({model_name})")
    plt.xlabel("Predicted Type")
    plt.ylabel("True Type")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def train_and_compare_classifiers(
    npz_path: Path = FASHION_MNIST_PATH,
    model_path: Path = TYPE_MODEL_PATH,
    metrics_path: Path = CLASSIFIER_METRICS_PATH,
    cm_path: Path = CONFUSION_MATRIX_PATH,
) -> dict:
    """Compare Logistic Regression vs Random Forest and save the best type classifier."""
    ensure_directories()
    splits = load_fashion_mnist_4class(npz_path)

    candidates = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    }

    comparison = {}
    trained_models = {}

    for name, model in candidates.items():
        model.fit(splits["x_train"], splits["y_train"])
        val_metrics = _evaluate_model(model, splits["x_val"], splits["y_val"])
        test_metrics = _evaluate_model(model, splits["x_test"], splits["y_test"])
        comparison[name] = {
            "val": val_metrics,
            "test": test_metrics,
        }
        trained_models[name] = model

    # Select winner on validation macro F1 so test data never leaks into model choice
    best_name = max(comparison, key=lambda k: comparison[k]["val"]["macro_f1"])
    best_model = trained_models[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path, compress=3)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    _save_confusion_matrix_plot(
        comparison[best_name]["test"]["confusion_matrix"], best_name, cm_path
    )

    summary = {
        "dataset": "Fashion-MNIST (10 classes -> 4 types, Bag dropped)",
        "split_sizes": {
            "train": int(len(splits["x_train"])),
            "val": int(len(splits["x_val"])),
            "test": int(len(splits["x_test"])),
        },
        "selected_model": best_name,
        "model_size_mb": model_size_mb,
        "comparison": comparison,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def load_type_classifier(model_path: Path = TYPE_MODEL_PATH):
    """Load the saved clothing type classifier from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Type classifier not found at {model_path}. Run `python src/classifier.py` first."
        )
    return joblib.load(model_path)


def predict_clothing_type(
    image_or_path: str | Path | np.ndarray,
    model=None,
    model_path: Path = TYPE_MODEL_PATH,
) -> dict:
    """Predict clothing type (top, bottom, footwear, jacket) from a photo or 28x28 array."""
    clf = model if model is not None else load_type_classifier(model_path)

    if isinstance(image_or_path, np.ndarray):
        arr = image_or_path
        if arr.shape != (28, 28):
            raise ValueError(f"Expected 28x28 array, got {arr.shape}")
    else:
        arr = preprocess_image(image_or_path)["fashion_mnist_28x28"]

    vec = (arr.reshape(1, -1).astype(np.float32)) / 255.0
    probs = clf.predict_proba(vec)[0]
    classes = list(clf.classes_)
    best_idx = int(np.argmax(probs))
    prob_map = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}

    return {
        "predicted_type": str(classes[best_idx]),
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": prob_map,
    }


if __name__ == "__main__":
    results = train_and_compare_classifiers()
    print("=== Stage 3: Type Classifier Results ===")
    print("Split sizes:", results["split_sizes"])
    print("Selected model:", results["selected_model"], f"({results['model_size_mb']} MB)")
    for name, m in results["comparison"].items():
        print(
            f"- {name}: val_acc={m['val']['accuracy']}, val_macro_f1={m['val']['macro_f1']}, "
            f"test_acc={m['test']['accuracy']}, test_macro_f1={m['test']['macro_f1']}"
        )
        print(f"  Test per-class F1: {m['test']['per_class_f1']}")
    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")
