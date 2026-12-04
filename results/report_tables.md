# Evaluation Report Tables (Real Experimental Outputs)

## 1. Fashion-MNIST 4-Class Type Classifier

Split sizes: train=45900, val=8100, test=9000. Selected model: **RandomForest** (4.5 MB).

| Model | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Top F1 | Bottom F1 | Footwear F1 | Jacket F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9326 | 0.9043 | 0.9316 | 0.9021 | 0.9245 | 0.9559 | 0.9987 | 0.7292 |
| RandomForest | 0.9458 | 0.9199 | 0.9429 | 0.9153 | 0.9377 | 0.9713 | 0.9988 | 0.7534 |

## 2. Polyvore Pair Compatibility & 1:19 Ranking Comparison

Pair split sizes: train=15975, val=3618, test=3462. Ranking evaluation uses **1 true match + 19 random negatives (20 candidates/query)** over 600 test queries. Selected model: **LightGBM**.

| Model | Val AUC | Test AUC | Balanced Acc | F1 | Hits@5 | Recall@5 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.6106 | 0.6028 | 0.5810 | 0.4456 | 0.3967 | 0.3967 | 0.2687 | 0.2687 |
| XGBoost | 0.6056 | 0.6046 | 0.5752 | 0.4402 | 0.3983 | 0.3983 | 0.2748 | 0.2748 |
| LogisticRegression | 0.5996 | 0.6001 | 0.5799 | 0.4672 | 0.3850 | 0.3850 | 0.2600 | 0.2600 |
| RandomBaseline | 0.5053 | 0.4804 | 0.4855 | 0.3823 | 0.2617 | 0.2617 | 0.1713 | 0.1713 |
| MajorityBaseline | 0.5000 | 0.5000 | 0.5000 | 0.0000 | 0.2300 | 0.2300 | 0.1712 | 0.1712 |

> **Note:** Pair compatibility AUC (~0.60) reflects the expressive ceiling of handcrafted global color/edge features alone without deep CNN embeddings (USE_CNN=False is left as future scope). Even with moderate visual AUC, combining it with weather rules, formality, and user ratings gives practical top-3 outfits.

