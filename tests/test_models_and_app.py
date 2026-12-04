"""Integration tests for trained models, SQLite CRUD flow, and Streamlit UI."""

from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest

from src import db
from src.classifier import load_type_classifier, predict_clothing_type
from src.compatibility import (
    build_cached_pair_scorer,
    compute_wardrobe_similarity_matrix,
    load_cooccurrence_stats,
    load_match_model,
)


def test_saved_type_classifier_loads_and_predicts():
    """Verify trained RandomForest classifier loads without TensorFlow and predicts."""
    clf = load_type_classifier()
    assert clf is not None
    arr = np.zeros((28, 28), dtype=np.uint8)
    arr[4:25, 8:13] = 200
    arr[4:25, 15:20] = 200
    arr[4:10, 8:20] = 210
    res = predict_clothing_type(arr, model=clf)
    assert res["predicted_type"] in {"top", "bottom", "footwear", "jacket"}
    assert 0.0 <= res["confidence"] <= 1.0


def test_saved_match_model_and_similarity():
    """Verify LightGBM match model and co-occurrence stats score pairs cleanly."""
    model = load_match_model()
    stats = load_cooccurrence_stats()
    assert model is not None
    assert stats is not None

    items = [
        {
            "item_id": 1,
            "type": "top",
            "color": "white",
            "pattern": "plain",
            "is_neutral": True,
            "feature_vector": [0.95, 0.95, 0.95, 0.0, 0.05, 0.95, 1.0, 0.02, 0.01, 0.0],
        },
        {
            "item_id": 2,
            "type": "bottom",
            "color": "navy",
            "pattern": "plain",
            "is_neutral": True,
            "feature_vector": [0.1, 0.15, 0.35, 0.62, 0.7, 0.35, 1.0, 0.03, 0.01, 0.0],
        },
    ]
    scorer = build_cached_pair_scorer(items, model=model)
    p = scorer(items[0], items[1])
    assert 0.0 <= p <= 1.0

    sim = compute_wardrobe_similarity_matrix(items, stats)
    assert sim.shape == (2, 2)
    assert 0.0 <= float(sim[0, 1]) <= 1.0


def test_sqlite_crud_and_delete_flow(tmp_path: Path):
    """Verify SQLite wardrobe add, tag edit, wear log, rating, and delete."""
    db_path = tmp_path / "wardrobe_test.db"
    db.init_db(db_path=db_path)

    iid = db.add_clothing_item(
        image_path="sample.jpg",
        item_type="top",
        color="blue",
        season="summer",
        occasion="casual",
        fabric="cotton",
        pattern="plain",
        is_neutral=False,
        feature_vector=[0.1] * 25,
        db_path=db_path,
    )
    assert len(db.get_wardrobe_items(db_path=db_path)) == 1

    db.update_clothing_item_tags(
        iid, "top", "navy", "all-season", "formal", "cotton", "plain", [0.2] * 25, db_path=db_path
    )
    updated = db.get_wardrobe_items(db_path=db_path)[0]
    assert updated["color"] == "navy"
    assert updated["occasion"] == "formal"

    oid = db.log_worn_outfit([iid], 0.85, event="formal", db_path=db_path)
    db.add_outfit_rating(oid, 5, db_path=db_path)
    assert len(db.get_ratings_with_outfits(db_path=db_path)) == 1

    assert db.delete_clothing_item(iid, db_path=db_path) is True
    assert db.get_wardrobe_items(db_path=db_path) == []


def test_page2_recommend_wear_and_rate_persists(tmp_path: Path, monkeypatch):
    """Prove via AppTest that Page 2 persists recommendations and logs worn outfits + ratings."""
    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "credentials.toml").write_text("[general]\nemail = ''\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("OPENWEATHER_API_KEY", "")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    test_db = tmp_path / "apptest.db"
    monkeypatch.setattr(db, "DB_PATH", test_db)
    db.init_db(test_db)
    for idx, t, fab in [
        (1, "top", "cotton"),
        (2, "top", "linen"),
        (3, "bottom", "cotton"),
        (4, "bottom", "denim"),
        (5, "footwear", "leather"),
        (6, "jacket", "wool"),
    ]:
        db.add_clothing_item(
            f"item_{idx}.jpg",
            t,
            "black" if idx % 2 else "white",
            "all-season",
            "casual",
            fab,
            "plain",
            True,
            [0.1] * 25,
            db_path=test_db,
        )

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=25)
    at.run()
    assert not at.exception

    # Navigate to Page 2 and confirm keyless live weather UI loads without API-key warnings
    at.sidebar.radio[0].set_value("2. Get Outfit").run()
    assert not at.exception
    assert not any("OPENWEATHER_API_KEY" in w.value for w in at.warning)
    assert any("City (Live Weather)" in t.label for t in at.text_input)

    # Click Recommend Top 3 Outfits
    rec_btn = [b for b in at.button if "Recommend" in b.label][0]
    rec_btn.click().run()
    assert not at.exception
    wear_buttons = [b for b in at.button if "Mark as Worn" in b.label]
    assert len(wear_buttons) >= 1

    # Click Mark as Worn Today and verify SQLite records it without losing results
    wear_buttons[0].click().run()
    assert not at.exception
    history = db.get_outfit_history(db_path=test_db)
    assert len(history) == 1

    # Click Save Rating on Page 2 and verify rating is saved
    rate_btn = [b for b in at.button if "Save Rating" in b.label][0]
    rate_btn.click().run()
    assert not at.exception
    history_after = db.get_outfit_history(db_path=test_db)
    assert history_after[0]["stars"] == 5

    # Navigate to Page 3 (Results) and Page 4 (Rate & Mark as Worn) cleanly
    at.sidebar.radio[0].set_value("3. Results").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("4. Rate & Mark as Worn").run()
    assert not at.exception
