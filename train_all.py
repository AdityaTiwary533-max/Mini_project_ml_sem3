"""Single-command pipeline to prepare data, train all models, and save evaluation outputs."""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import POLYVORE_SUBSET_DIR, RESULTS_DIR, ensure_directories
from data.download_data import validate_all
from src.classifier import train_and_compare_classifiers
from src.compatibility import (
    compute_wardrobe_similarity_matrix,
    load_cooccurrence_stats,
    load_or_build_polyvore_features,
    train_and_compare_match_models,
)
from src.evaluate import (
    save_pca_scatter,
    save_wardrobe_heatmap,
    write_metrics_and_tables,
)


def generate_wardrobe_visuals(max_items: int = 30) -> None:
    """Create sample wardrobe similarity heatmap and 2D PCA scatter plot in results/."""
    items_map, _ = load_or_build_polyvore_features(POLYVORE_SUBSET_DIR)
    cooccur_stats = load_cooccurrence_stats()

    # Take a balanced sample across types so plots stay legible
    sample = []
    per_type_counts = {"top": 0, "bottom": 0, "footwear": 0, "jacket": 0}
    limit_per_type = max(4, max_items // 4)
    for item in items_map.values():
        t = item["type"]
        if t in per_type_counts and per_type_counts[t] < limit_per_type:
            sample.append(item)
            per_type_counts[t] += 1
        if len(sample) >= max_items:
            break

    if len(sample) < 4:
        return

    sim_matrix = compute_wardrobe_similarity_matrix(sample, cooccur_stats)
    labels = [f"{it['type'][:3]}-{it['color'][:4]}-{idx+1}" for idx, it in enumerate(sample)]
    feat_matrix = np.asarray([it["feature_vector"] for it in sample], dtype=np.float32)
    item_types = [it["type"] for it in sample]

    save_wardrobe_heatmap(sim_matrix, labels, RESULTS_DIR / "wardrobe_similarity_heatmap.png")
    save_pca_scatter(feat_matrix, item_types, RESULTS_DIR / "pca_scatter.png")


def main() -> None:
    """Run full training, evaluation, and artifact generation end-to-end."""
    ensure_directories()
    print("=== [1/4] Validating / Downloading Datasets ===")
    validate_all()

    print("\n=== [2/4] Training Type Classifier (Fashion-MNIST) ===")
    clf_summary = train_and_compare_classifiers()
    print(f"Selected classifier: {clf_summary['selected_model']} ({clf_summary['model_size_mb']} MB)")

    print("\n=== [3/4] Training Match Models (Polyvore Subset) ===")
    match_summary = train_and_compare_match_models()
    print(f"Selected match model: {match_summary['selected_model']} ({match_summary['model_size_mb']} MB)")

    print("\n=== [4/4] Saving Combined Metrics, Tables & Wardrobe Visuals ===")
    metrics_path, tables_path = write_metrics_and_tables(
        classifier_summary=clf_summary,
        match_summary=match_summary,
        results_dir=RESULTS_DIR,
    )
    generate_wardrobe_visuals(max_items=30)

    print(f"Metrics JSON: {metrics_path}")
    print(f"Report Tables: {tables_path}")
    print("\n=== Final Summary ===")
    print(json.dumps({"classifier": clf_summary["selected_model"], "match_model": match_summary["selected_model"]}, indent=2))


if __name__ == "__main__":
    main()
