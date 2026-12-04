# Personalized Clothing Recommendation System (Project 100)

A beginner-friendly, explainable ML + Mathematical Optimization web app that recommends the **Top 3 diverse outfits from your own uploaded wardrobe** based on live weather, event type, recent wear history, and star ratings.

---

## Key Features
- **Upload & Auto-Tag (`OpenCV` + `KMeans` + `RandomForest`)**: Removes backgrounds via GrabCut (with center-crop fallback), extracts dominant color (`HSV` + color name + neutral flag) and texture (`plain` vs `patterned`), predicts clothing type (`top`, `bottom`, `footwear`, `jacket`), and lets you confirm/edit tags. Uploaded photos never re-stage after saving, and discarded items clean up their temporary image files.
- **Outfit Compatibility & Item Similarity (`LightGBM` + `Polyvore`)**: Learns pairwise compatibility from a `7,501`-item Polyvore subset using handcrafted color/texture/type features, plus cosine + co-occurrence similarity.
- **Linear Outfit Optimizer (`PuLP` MILP + `SciPy` Cross-Check)**: Selects the Top 3 diverse outfits (differing in at least 2 items) with relative Suitability scores (`0–100%`), enforcing cold-weather jackets (`< 18 C`), warm/hot penalties against winter/heavy items (`> 24 C` and `>= 28 C`), rainy-day closed footwear (using confirmed tags), event formality, and a 7-day repeat penalty.
- **Live Weather & Optional Calendar**: Automatically fetches live weather for any city via **Open-Meteo** (no API key needed) or optional OpenWeather API, backed by a **city-keyed** JSON cache and manual overrides, plus an optional read-only Google Calendar event detector with dropdown fallback.
- **SQLite Storage & History**: Stores items, worn outfits, and 1–5 star ratings locally; supports marking outfits as worn and rating directly from the recommendation page.

---

## Project Structure

```text
Mini_project_ml_sem3/
├── app.py                     # 4-page Streamlit web app
├── train_all.py               # Single-command training + evaluation pipeline
├── requirements.txt           # Pinned deployment dependencies (no TensorFlow)
├── requirements-train.txt     # Training, dataset download, and pytest dependencies
├── pytest.ini
├── .env.example
├── .gitignore
├── .streamlit/config.toml
├── config/settings.py         # Paths, thresholds (18/24/28 C), tags, secrets helper
├── data/
│   ├── download_data.py       # Downloads Fashion-MNIST, Polyvore subset, checks DeepFashion
│   └── ...                    # Cached datasets & SQLite DB (git-ignored)
├── src/
│   ├── preprocess.py          # Resize, GrabCut + fallback, 28x28 Fashion-MNIST format
│   ├── features.py            # KMeans k=3 color, edge/variance texture, feature vectors
│   ├── classifier.py          # Fashion-MNIST 4-class LogReg vs RandomForest
│   ├── compatibility.py       # Polyvore pair features, LightGBM/XGBoost/LogReg + baselines
│   ├── preference.py          # 1-5 star rating bonuses
│   ├── optimizer.py           # PuLP MILP Top-3 diverse optimizer + SciPy MILP cross-check
│   ├── weather.py             # OpenWeather + keyless Open-Meteo client & city cache
│   ├── calendar_client.py     # Optional Google Calendar OAuth2 read-only client
│   ├── db.py                  # SQLite CRUD + audit logging
│   └── evaluate.py            # Custom Hits@K, MRR, Precision@K, Recall@K, MAP, plots
├── models/                    # Small compressed joblib models (~4.9 MB total)
├── results/                   # metrics.json, report_tables.md, confusion matrix, ROC, PCA, heatmap
└── tests/                     # Pytest suite (13 tests including Streamlit AppTest)
```

---

## Local Setup & Run

### 1. Create virtual environment & install packages
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-train.txt
```

### 2. Configure secrets locally (optional for offline mode)
Copy `.env.example` to `.env`:
```env
OPENWEATHER_API_KEY=your_openweather_api_key_here
DEFAULT_CITY=Mathura
GOOGLE_CALENDAR_CREDENTIALS=credentials.json
```
*(Optional: If no OpenWeather API key is set, the app automatically uses **Open-Meteo** for live city weather with zero setup, plus offline city-cached/default or manual overrides.)*

### 3. Download datasets & train all models
```powershell
python train_all.py
```

### 4. Run tests
```powershell
pytest -v
```

### 5. Launch the Streamlit app
```powershell
streamlit run app.py
```

---

## Real Experimental Results

### Fashion-MNIST 4-Class Type Classifier
Split sizes: `train=45,900`, `val=8,100`, `test=9,000` (`Bag` dropped). Selected model: **RandomForest** (`4.5 MB`).

| Model | Val Acc | Val Macro-F1 | Test Acc | Test Macro-F1 | Top F1 | Bottom F1 | Footwear F1 | Jacket F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9326 | 0.9043 | 0.9316 | 0.9021 | 0.9245 | 0.9559 | 0.9987 | 0.7292 |
| RandomForest | 0.9458 | 0.9199 | 0.9429 | 0.9153 | 0.9377 | 0.9713 | 0.9988 | 0.7534 |

### Polyvore Pair Compatibility & 1:19 Ranking Comparison
Pair split sizes: `train=15,975`, `val=3,618`, `test=3,462`. Ranking evaluation uses **1 true match + 19 random negatives (20 candidates/query)** over **600 test queries**. Selected model: **LightGBM** (`0.305 MB`).

| Model | Val AUC | Test AUC | Balanced Acc | F1 | Hits@5 | Recall@5 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.6106 | 0.6028 | 0.5810 | 0.4456 | 0.3967 | 0.3967 | 0.2687 | 0.2687 |
| XGBoost | 0.6056 | 0.6046 | 0.5752 | 0.4402 | 0.3983 | 0.3983 | 0.2748 | 0.2748 |
| LogisticRegression | 0.5996 | 0.6001 | 0.5799 | 0.4672 | 0.3850 | 0.3850 | 0.2600 | 0.2600 |
| RandomBaseline | 0.5053 | 0.4804 | 0.4855 | 0.3823 | 0.2617 | 0.2617 | 0.1713 | 0.1713 |
| MajorityBaseline | 0.5000 | 0.5000 | 0.5000 | 0.0000 | 0.2300 | 0.2300 | 0.1712 | 0.1712 |

> **Why Pair AUC is ~0.60:** Handcrafted global color (`KMeans` RGB/HSV) and texture (`Canny` edge density, pixel variance) features capture basic color harmony and plain-vs-patterned balance, which lifts `Hits@5` from `0.2617` (random) to `~0.40`. However, global statistics cannot capture fine garment cut, fabric drape, or brand style—those require deep CNN embeddings (`USE_CNN=False` is kept as documented future scope).

---

## Limitations
1. **Fashion-MNIST vs. Real User Photos:** The type classifier is trained on `28x28` grayscale Zalando product silhouettes (`94.29%` test accuracy), whereas real phone photos vary in lighting, wrinkles, hangers, and backgrounds. Therefore, real-photo predictions can be lower and the UI explicitly lets users confirm or edit tags before saving.
2. **Moderate Match-Model AUC (~0.60):** Because `USE_CNN=False` avoids PyTorch/deep CNN embeddings to keep the system lightweight and CPU-only, visual compatibility alone is a weak signal; the optimizer relies on combining it with hard weather rules, event formality, ratings, and repeat penalties.
3. **Ephemeral Storage on Streamlit Community Cloud:** SQLite (`data/wardrobe.db`) and uploaded photos (`data/wardrobe_images/`) live on the container's local disk. On Streamlit Community Cloud, container restarts or redeployments reset local storage unless backed by an external database/object store in future work.

---

## Deploying to Streamlit Community Cloud
1. **Push your repo to GitHub** (`.gitignore` excludes `.env`, `data/*.db`, `data/fashion_mnist.npz`, `data/polyvore_*`, `logs/`, and `.venv/`, while keeping the small pinned `models/*.joblib` and `results/*` files).
2. Open [share.streamlit.io](https://share.streamlit.io) and connect your GitHub repository.
3. Set **Main file path** to `app.py`. `requirements.txt` pins exact versions (`scikit-learn==1.9.1`, `lightgbm==4.7.0`, `numpy==2.5.5`, `pandas==3.1.2`, `joblib==1.6.0`, `streamlit>=1.40`) matching the trained `.joblib` artifacts and excludes TensorFlow.
4. Under **App Settings → Secrets**, add:
   ```toml
   OPENWEATHER_API_KEY = "your_openweather_api_key_here"
   DEFAULT_CITY = "Mathura"
   ```
5. Click **Deploy**.
