# Viva Preparation Notes (Project 100)

A plain-English guide to every module in this project, design limitations, and likely examiner questions with crisp answers.

---

## 1. Module-by-Module Explanation (Plain English)

### `config/settings.py`
Stores file paths, `RANDOM_SEED = 42`, dataset subset size (`POLYVORE_SUBSET_SIZE = 7500`), weather thresholds (`COLD_TEMP_THRESHOLD_C = 18.0`, `WARM_TEMP_THRESHOLD_C = 24.0`, `HOT_TEMP_THRESHOLD_C = 28.0`), `REPEAT_WINDOW_DAYS = 7`, tag vocabularies (including `"sandal"` for open-toe footwear), Fashion-MNIST 10-to-4 mapping, and `get_secret()`.

### `data/download_data.py`
- **Fashion-MNIST**: downloaded once via `keras.datasets.fashion_mnist` and saved as `data/fashion_mnist.npz` (`60,000` train, `10,000` test) so deployment never needs TensorFlow.
- **Polyvore Outfits**: downloads `Stylique/Polyvore` metadata/splits via `snapshot_download` and extracts a deterministic `7,501`-item / `2,689`-outfit subset via HTTP Range requests on `images.zip`.
- **DeepFashion**: checks `data/deepfashion/` and skips gracefully with instructions if absent.

### `src/preprocess.py`
1. **Load & Resize**: fixes EXIF rotation with Pillow, validates corrupt files with friendly errors, and resizes to `224x224`.
2. **Background Removal (`GrabCut`)**: runs OpenCV `cv2.grabCut` inside an `8%`-margin rectangle; falls back to a `70%` center crop if the foreground fraction is `< 5%` or `> 95%`.
3. **Fashion-MNIST Formatting**: crops tightly around the mask, ensures a light garment on a `0` black background, and centers it into `28x28` grayscale.

### `src/features.py`
Extracts explainable handcrafted features cached at upload time:
- **Dominant Color (`KMeans k=3`)**: clusters foreground RGB pixels into 3 clusters, picks the largest cluster, converts to readable `HSV`, maps to a color name, and sets `is_neutral`.
- **Texture (`Canny` + `Variance`)**: measures edge density and pixel variance on grayscale foreground pixels to classify `plain` vs `patterned`.

### `src/classifier.py`
Maps Fashion-MNIST's 10 classes into 4 wardrobe types (`top`, `bottom`, `footwear`, `jacket`) and drops `Bag`. Compares `LogisticRegression` (`93.16%` test acc) vs `RandomForest` (`94.29%` test acc) on `45,900` train / `8,100` val / `9,000` test, saving `RandomForest` (`4.5 MB`) to `models/type_classifier.joblib`.

### `src/compatibility.py` & `src/evaluate.py`
- Extracts and caches handcrafted features for `7,501` Polyvore items.
- Uses Polyvore's disjoint `train/valid/test` splits with `class_weight="balanced"` and compares **LightGBM** (`test_auc=0.6028`, `bal_acc=0.5810`, `Hits@5=0.3967`, `MRR=0.2687`), **XGBoost**, and **LogisticRegression** against **RandomBaseline** (`Hits@5=0.2617`) and **MajorityBaseline** (`F1=0.0000`) on **1 true match + 19 random negatives per query** (`600` test queries).
- `evaluate.py` implements `Precision@K`, `Recall@K`, `Hits@K`, `MRR`, and `MAP` from scratch.
- Also computes **Item Similarity** = `0.7 * cosine_similarity(features) + 0.3 * cooccurrence_score` from training outfits.

### `src/preference.py`
Converts 1–5 star outfit ratings into small bounded adjustments (`5 stars = +0.12`, `4 = +0.06`, `3 = 0`, `2 = -0.05`, `1 = -0.10`) averaged per item and per pair.

### `src/optimizer.py`
Solves outfit selection as a **Mixed-Integer Linear Program (MILP)** with PuLP (`CBC`):
- **Binary Variables**: one binary variable per valid `(top, bottom)` pair (keeps pairwise scores linear!), plus binary variables for `footwear` and `jacket`.
- **Weather & Event Constraints**:
  - Jacket mandatory when `temp_c < 18 C` (if available).
  - Above `24 C` (`WARM_TEMP_THRESHOLD_C`): penalizes winter-season / heavy-fabric items and makes jackets optional with a strong penalty; above `28 C`, excludes jackets and filters for light items.
  - Rainy weather requires closed footwear (`is_closed_footwear` checks only user-confirmed tags like `fabric != 'sandal'`, never image filenames or summer shortcuts).
  - Event formality filtering and 7-day repeat penalty (yesterday never #1).
- **Diversity & Relative Suitability Score**:
  - Each subsequent outfit (`rank 2, 3`) adds a linear diversity constraint requiring it to differ from every earlier outfit in **at least 2 items** (with graceful fallback on tiny wardrobes).
  - Ranks 1–3 are scored relative to the wardrobe's feasible objective range as **Suitability score (`0–100%`)** rather than a saturating sigmoid.
- **SciPy Cross-Check**: `solve_best_outfit_scipy()` builds the identical matrices for `scipy.optimize.milp` and verifies matching Rank 1 results.

### `src/weather.py`, `src/calendar_client.py`, `src/db.py`, `app.py`
- `weather.py`: Live weather client supporting **OpenWeather** (if `OPENWEATHER_API_KEY` is configured) and automatic keyless **Open-Meteo** geocoding + current weather for any city, with a **city-keyed** JSON cache (`by_city`) offline fallback.
- `app.py`: 4-page Streamlit UI where Page 2 stores results in `st.session_state` outside the Recommend button so "Mark as Worn Today" and inline star ratings work cleanly without losing results; Page 1 uses a dynamic uploader counter + `saved_upload_keys` + Discard file cleanup so saved photos never re-stage or leave orphan files.

---

## 2. Known Limitations
1. **Fashion-MNIST vs. Real Photos:** Catalog silhouettes (`28x28` grayscale) differ from smartphone photos (folds, lighting, varied backgrounds), so users confirm/edit predicted tags at upload time.
2. **Moderate Match AUC (~0.60):** Handcrafted global color/edge features capture color harmony well enough to beat random/majority baselines (`Hits@5` `0.3967` vs `0.2617`), but lack deep semantic style features (`USE_CNN=False` future scope).
3. **Temporary Cloud Storage:** On Streamlit Community Cloud, local SQLite (`wardrobe.db`) and `wardrobe_images/` reset when the container restarts.

---

## 3. Likely Viva Questions & Short Answers

**Q1. Why did you replace accuracy with Balanced Accuracy, F1, Hits@K, and MRR?**  
A: When negatives outnumber positives (e.g., 1:4 or 1:19), a dummy majority classifier that always predicts `0` gets 80% accuracy while being useless (`F1 = 0`). Balanced accuracy (`0.50` for dummy vs `0.5810` for LightGBM) and `1:19` ranking metrics (`Hits@5 = 0.3967` vs `0.2617` random, `MRR = 0.2687` vs `0.1713` random) give an honest evaluation.

**Q2. How do you stop Top-3 outfits from being near-duplicates that only swap shoes?**  
A: For every outfit selected at rank `r`, we add a linear diversity constraint requiring the next outfit to overlap in at most `|S_r| - 2` items (so at least 2 items must change).

**Q3. Why use a relative Suitability score instead of a raw sigmoid confidence?**  
A: A fixed sigmoid saturated all top-3 outfits near `98%` when objective values were around `7.1`. Normalizing top-k objectives against the wardrobe's feasible objective bounds produces distinct, strictly ordered Suitability scores (`Rank 1 > Rank 2 > Rank 3`).

**Q4. Why did you check `is_closed_footwear` with confirmed tags instead of filenames or `season == 'summer'`?**  
A: Uploaded files get random timestamped filenames, and people wear closed canvas/leather sneakers in summer. Relying solely on user-confirmed tags (`fabric == 'sandal'` or `footwear_style == 'open'`) is reliable and explainable.

**Q5. Why pin exact package versions in `requirements.txt`?**  
A: `joblib` serializes scikit-learn and LightGBM objects tied to internal class/array layouts (`scikit-learn==1.9.1`, `lightgbm==4.7.0`, `numpy==2.5.5`, `pandas==3.1.2`, `joblib==1.6.0`). Pinning ensures Streamlit Community Cloud loads `models/*.joblib` without version mismatch errors.

**Q6. Why did you make each `(top, bottom)` PAIR a binary variable in PuLP?**  
A: Multiplying `x_top * x_bottom` is quadratic (non-linear). Precomputing `(top, bottom)` pair variables keeps the entire optimization linear (MILP), solving 50 items in `< 0.2 s` and matching `scipy.optimize.milp`.

**Q7. How do you avoid data leakage in Polyvore compatibility?**  
A: We split using Polyvore's disjoint splits, compute co-occurrence stats only on `train`, and exclude raw co-occurrence counts from LightGBM's supervised pair features.
