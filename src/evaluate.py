"""Custom ranking metrics (Hits@K, MRR, Precision@K, Recall@K, MAP) and report plots."""

import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RESULTS_DIR


def precision_at_k(y_true: Sequence[int], y_scores: Sequence[float], k: int) -> float:
    """Fraction of the top-k highest-scored items that are true matches."""
    if k <= 0 or len(y_true) == 0:
        return 0.0
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_scores, dtype=float)
    top_k = min(k, len(y_arr))
    order = np.argsort(-s_arr, kind="mergesort")[:top_k]
    return float(np.sum(y_arr[order] == 1) / top_k)


def recall_at_k(y_true: Sequence[int], y_scores: Sequence[float], k: int) -> float:
    """Fraction of all true matches captured within the top-k scored items."""
    if k <= 0 or len(y_true) == 0:
        return 0.0
    y_arr = np.asarray(y_true, dtype=int)
    total_pos = int(np.sum(y_arr == 1))
    if total_pos == 0:
        return 0.0
    s_arr = np.asarray(y_scores, dtype=float)
    top_k = min(k, len(y_arr))
    order = np.argsort(-s_arr, kind="mergesort")[:top_k]
    return float(np.sum(y_arr[order] == 1) / total_pos)


def hits_at_k(y_true: Sequence[int], y_scores: Sequence[float], k: int) -> float:
    """Return 1.0 if at least one true match appears in the top-k ranked items."""
    if k <= 0 or len(y_true) == 0:
        return 0.0
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_scores, dtype=float)
    top_k = min(k, len(y_arr))
    order = np.argsort(-s_arr, kind="mergesort")[:top_k]
    return 1.0 if np.any(y_arr[order] == 1) else 0.0


def reciprocal_rank(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
    """Reciprocal of the 1-based rank of the highest-scored true match."""
    if len(y_true) == 0:
        return 0.0
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_scores, dtype=float)
    order = np.argsort(-s_arr, kind="mergesort")
    sorted_labels = y_arr[order]
    pos_indices = np.where(sorted_labels == 1)[0]
    if len(pos_indices) == 0:
        return 0.0
    return float(1.0 / (int(pos_indices[0]) + 1))


def mean_reciprocal_rank(
    queries: Iterable[tuple[Sequence[int], Sequence[float]]],
) -> float:
    """Mean Reciprocal Rank (MRR) across a list of ranked queries."""
    rr_scores = [reciprocal_rank(y_t, y_s) for y_t, y_s in queries]
    if not rr_scores:
        return 0.0
    return float(np.mean(rr_scores))


def average_precision(y_true: Sequence[int], y_scores: Sequence[float]) -> float:
    """Average Precision (AP) for one ranked list of binary relevance labels."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_scores, dtype=float)
    total_pos = int(np.sum(y_arr == 1))
    if total_pos == 0:
        return 0.0

    order = np.argsort(-s_arr, kind="mergesort")
    sorted_labels = y_arr[order]

    hits = 0
    precisions = []
    for idx, label in enumerate(sorted_labels, start=1):
        if label == 1:
            hits += 1
            precisions.append(hits / idx)
    return float(np.sum(precisions) / total_pos)


def mean_average_precision(
    queries: Iterable[tuple[Sequence[int], Sequence[float]]],
) -> float:
    """Mean Average Precision (MAP) across multiple ranked query lists."""
    ap_scores = [average_precision(y_t, y_s) for y_t, y_s in queries]
    if not ap_scores:
        return 0.0
    return float(np.mean(ap_scores))


def save_roc_curve_plot(roc_data: dict[str, dict], output_path: Path) -> None:
    """Plot and save ROC curves comparing compatibility models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.5, 5))
    for model_name, curve in roc_data.items():
        plt.plot(
            curve["fpr"],
            curve["tpr"],
            linewidth=2,
            label=f"{model_name} (AUC = {curve['auc']:.4f})",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random baseline (0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Outfit Compatibility ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_wardrobe_heatmap(
    similarity_matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
) -> None:
    """Plot and save an item-to-item cosine similarity heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        similarity_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
    )
    plt.title("Wardrobe Item Feature Similarity Heatmap")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_pca_scatter(
    feature_matrix: np.ndarray,
    item_types: list[str],
    output_path: Path,
) -> None:
    """Project handcrafted item features to 2D with PCA and save scatter plot."""
    if len(feature_matrix) < 2:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(feature_matrix)
    explained = pca.explained_variance_ratio_ * 100.0

    plt.figure(figsize=(7, 5))
    for t in sorted(set(item_types)):
        mask = [idx for idx, val in enumerate(item_types) if val == t]
        plt.scatter(coords[mask, 0], coords[mask, 1], label=t, alpha=0.8, s=55)

    plt.xlabel(f"PC1 ({explained[0]:.1f}% var)")
    plt.ylabel(f"PC2 ({explained[1]:.1f}% var)")
    plt.title("2D PCA Projection of Wardrobe Item Features")
    plt.legend(title="Type")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_metrics_and_tables(
    classifier_summary: dict | None = None,
    match_summary: dict | None = None,
    results_dir: Path = RESULTS_DIR,
) -> tuple[Path, Path]:
    """Write combined real metrics.json and Markdown tables in results/report_tables.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.json"
    tables_path = results_dir / "report_tables.md"

    combined = {}
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            combined = json.load(handle)

    if classifier_summary is not None:
        combined["classifier"] = classifier_summary
    if match_summary is not None:
        combined["match_model"] = match_summary

    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)

    lines = ["# Evaluation Report Tables (Real Experimental Outputs)\n"]
    if "classifier" in combined:
        clf = combined["classifier"]
        lines.append("## 1. Fashion-MNIST 4-Class Type Classifier\n")
        lines.append(
            f"Split sizes: train={clf['split_sizes']['train']}, "
            f"val={clf['split_sizes']['val']}, test={clf['split_sizes']['test']}. "
            f"Selected model: **{clf['selected_model']}** ({clf['model_size_mb']} MB).\n"
        )
        lines.append(
            "| Model | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Top F1 | Bottom F1 | Footwear F1 | Jacket F1 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, data in clf["comparison"].items():
            v = data["val"]
            t = data["test"]
            pf = t["per_class_f1"]
            lines.append(
                f"| {name} | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | "
                f"{t['accuracy']:.4f} | {t['macro_f1']:.4f} | "
                f"{pf.get('top', 0):.4f} | {pf.get('bottom', 0):.4f} | "
                f"{pf.get('footwear', 0):.4f} | {pf.get('jacket', 0):.4f} |"
            )
        lines.append("")

    if "match_model" in combined:
        mm = combined["match_model"]
        k_val = mm.get("k", 5)
        lines.append("## 2. Polyvore Pair Compatibility & 1:19 Ranking Comparison\n")
        lines.append(
            f"Pair split sizes: train={mm['split_sizes']['train']}, "
            f"val={mm['split_sizes']['val']}, test={mm['split_sizes']['test']}. "
            f"Ranking evaluation uses **1 true match + 19 random negatives (20 candidates/query)** "
            f"over {mm.get('ranking_queries_test', 0)} test queries. "
            f"Selected model: **{mm['selected_model']}**.\n"
        )
        lines.append(
            f"| Model | Val AUC | Test AUC | Balanced Acc | F1 | Hits@{k_val} | Recall@{k_val} | MRR | MAP |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, data in mm["comparison"].items():
            v = data["val"]
            t = data["test"]
            lines.append(
                f"| {name} | {v['auc']:.4f} | {t['auc']:.4f} | "
                f"{t['balanced_accuracy']:.4f} | {t['f1']:.4f} | "
                f"{t['hits_at_k']:.4f} | {t['recall_at_k']:.4f} | "
                f"{t['mrr']:.4f} | {t['map']:.4f} |"
            )
        if mm.get("note"):
            lines.append(f"\n> **Note:** {mm['note']}\n")
        lines.append("")

    with tables_path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    return metrics_path, tables_path
