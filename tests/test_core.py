"""Pytest suite for preprocessing, handcrafted features, metrics, weather, and optimizer."""

from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluate import (
    average_precision,
    hits_at_k,
    mean_average_precision,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.features import extract_item_features
from src.optimizer import (
    is_closed_footwear,
    recommend_outfits,
    solve_best_outfit_scipy,
)
from src.preference import compute_preference_tables, score_outfit_preference
from src.preprocess import preprocess_image
from src.weather import _is_rainy_text, _save_weather_cache, get_weather, wmo_code_to_condition


def _make_sample_wardrobe() -> list[dict]:
    """Build a realistic multi-category wardrobe for deterministic tests."""
    return [
        {"item_id": 1, "type": "top", "color": "white", "season": "summer", "occasion": "formal", "fabric": "cotton", "pattern": "plain", "is_neutral": True},
        {"item_id": 2, "type": "top", "color": "red", "season": "all-season", "occasion": "casual", "fabric": "cotton", "pattern": "patterned", "is_neutral": False},
        {"item_id": 3, "type": "top", "color": "navy", "season": "winter", "occasion": "formal", "fabric": "wool", "pattern": "plain", "is_neutral": True},
        {"item_id": 4, "type": "top", "color": "grey", "season": "all-season", "occasion": "formal", "fabric": "cotton", "pattern": "plain", "is_neutral": True},
        {"item_id": 5, "type": "top", "color": "blue", "season": "summer", "occasion": "casual", "fabric": "linen", "pattern": "plain", "is_neutral": False},
        {"item_id": 6, "type": "bottom", "color": "black", "season": "all-season", "occasion": "formal", "fabric": "cotton", "pattern": "plain", "is_neutral": True},
        {"item_id": 7, "type": "bottom", "color": "navy", "season": "winter", "occasion": "formal", "fabric": "wool", "pattern": "plain", "is_neutral": True},
        {"item_id": 8, "type": "bottom", "color": "blue", "season": "all-season", "occasion": "casual", "fabric": "denim", "pattern": "plain", "is_neutral": False},
        {"item_id": 9, "type": "bottom", "color": "beige", "season": "summer", "occasion": "casual", "fabric": "linen", "pattern": "plain", "is_neutral": True},
        {"item_id": 15, "type": "bottom", "color": "grey", "season": "all-season", "occasion": "formal", "fabric": "polyester", "pattern": "plain", "is_neutral": True},
        {"item_id": 10, "type": "footwear", "color": "black", "season": "all-season", "occasion": "formal", "fabric": "leather", "pattern": "plain", "is_neutral": True},
        {"item_id": 11, "type": "footwear", "color": "brown", "season": "summer", "occasion": "formal", "fabric": "leather", "pattern": "plain", "is_neutral": True},
        {"item_id": 12, "type": "footwear", "color": "beige", "season": "summer", "occasion": "casual", "fabric": "sandal", "pattern": "plain", "is_neutral": True},
        {"item_id": 13, "type": "jacket", "color": "black", "season": "winter", "occasion": "formal", "fabric": "wool", "pattern": "plain", "is_neutral": True},
        {"item_id": 14, "type": "jacket", "color": "grey", "season": "all-season", "occasion": "casual", "fabric": "polyester", "pattern": "plain", "is_neutral": True},
        {"item_id": 16, "type": "jacket", "color": "navy", "season": "all-season", "occasion": "formal", "fabric": "cotton", "pattern": "plain", "is_neutral": True},
    ]


def test_feature_extraction_color_and_texture(tmp_path: Path):
    """Verify GrabCut, KMeans dominant color, texture classification, and 28x28 export."""
    plain_img = np.full((220, 220, 3), 245, dtype=np.uint8)
    cv2.rectangle(plain_img, (50, 35), (170, 185), (25, 70, 195), -1)
    plain_path = tmp_path / "plain_blue.png"
    cv2.imwrite(str(plain_path), cv2.cvtColor(plain_img, cv2.COLOR_RGB2BGR))

    feat_plain = extract_item_features(plain_path, item_type="top")
    assert feat_plain["color_info"]["color_name"] == "blue"
    assert feat_plain["color_info"]["is_neutral"] is False
    assert feat_plain["texture_info"]["pattern"] == "plain"
    assert feat_plain["fashion_mnist_28x28"].shape == (28, 28)
    assert len(feat_plain["feature_vector"]) == 25

    striped = np.full((220, 220, 3), 245, dtype=np.uint8)
    cv2.rectangle(striped, (50, 35), (170, 185), (190, 35, 35), -1)
    for y in range(40, 180, 10):
        cv2.line(striped, (55, y), (165, y), (250, 250, 250), 3)
    pat_path = tmp_path / "striped_red.png"
    cv2.imwrite(str(pat_path), cv2.cvtColor(striped, cv2.COLOR_RGB2BGR))

    feat_pat = extract_item_features(pat_path, item_type="top")
    assert feat_pat["texture_info"]["pattern"] == "patterned"


def test_preprocess_fallback_and_bad_image(tmp_path: Path):
    """Verify center-crop fallback on flat images and friendly error on corrupt files."""
    flat = np.full((200, 200, 3), 130, dtype=np.uint8)
    flat_path = tmp_path / "flat.png"
    cv2.imwrite(str(flat_path), cv2.cvtColor(flat, cv2.COLOR_RGB2BGR))
    res = preprocess_image(flat_path)
    assert res["method"] == "center_crop_fallback"

    bad_path = tmp_path / "corrupt.jpg"
    bad_path.write_text("invalid bytes")
    with pytest.raises(ValueError, match="valid image"):
        preprocess_image(bad_path)


def test_custom_ranking_metrics():
    """Verify Hits@K, MRR, Precision@K, Recall@K, AP, and MAP exact values."""
    y_true = [1, 0, 1, 0, 1]
    y_scores = [0.9, 0.8, 0.7, 0.4, 0.2]
    assert precision_at_k(y_true, y_scores, 3) == pytest.approx(2 / 3)
    assert recall_at_k(y_true, y_scores, 3) == pytest.approx(2 / 3)
    assert hits_at_k([0, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 2) == 1.0
    assert hits_at_k([0, 0, 0, 1], [0.9, 0.8, 0.2, 0.1], 2) == 0.0
    assert reciprocal_rank([0, 1, 0], [0.9, 0.8, 0.1]) == pytest.approx(0.5)
    assert mean_reciprocal_rank([([1, 0], [0.9, 0.1]), ([0, 1], [0.9, 0.1])]) == pytest.approx(0.75)
    assert average_precision(y_true, y_scores) == pytest.approx((1.0 + 2 / 3 + 3 / 5) / 3.0)
    assert mean_average_precision([(y_true, y_scores), ([0, 1], [0.2, 0.9])]) == pytest.approx(
        (((1.0 + 2 / 3 + 3 / 5) / 3.0) + 1.0) / 2.0
    )


def test_weather_city_keyed_cache_and_warning(tmp_path: Path):
    """Verify cache is keyed per city and offline fallback emits a clear warning."""
    cache_file = tmp_path / "weather_cache.json"
    _save_weather_cache(
        {"city": "Agra", "temp_c": 19.5, "condition": "mist", "is_rainy": False},
        cache_file,
        "Agra",
    )
    _save_weather_cache(
        {"city": "Mumbai", "temp_c": 31.0, "condition": "rain", "is_rainy": True},
        cache_file,
        "Mumbai",
    )

    agra = get_weather("Agra", api_key="", cache_path=cache_file, allow_live_fallback=False)
    mumbai = get_weather("Mumbai", api_key="", cache_path=cache_file, allow_live_fallback=False)
    jaipur = get_weather("Jaipur", api_key="", cache_path=cache_file, allow_live_fallback=False)

    assert agra["source"] == "cache_fallback" and agra["temp_c"] == 19.5
    assert mumbai["source"] == "cache_fallback" and mumbai["temp_c"] == 31.0
    assert jaipur["source"] == "default_fallback"
    assert "Live weather unavailable" in jaipur["warning"]


def test_wmo_codes_and_keyless_open_meteo(monkeypatch, tmp_path: Path):
    """Verify Open-Meteo geocoding + forecast works without an API key."""
    assert wmo_code_to_condition(0) == "clear sky"
    assert wmo_code_to_condition(63) == "moderate rain"
    assert _is_rainy_text(wmo_code_to_condition(63)) is True
    assert _is_rainy_text(wmo_code_to_condition(95)) is True

    class _FakeResp:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, params=None, timeout=6):
        if "geocoding-api.open-meteo.com" in url:
            return _FakeResp({"results": [{"name": "Shimla", "country": "India", "latitude": 31.1, "longitude": 77.17}]})
        return _FakeResp(
            {
                "current": {
                    "temperature_2m": 9.4,
                    "apparent_temperature": 7.8,
                    "relative_humidity_2m": 72,
                    "weather_code": 61,
                    "wind_speed_10m": 8.5,
                }
            }
        )

    monkeypatch.setattr("src.weather.requests.get", _fake_get)
    cache_file = tmp_path / "weather_cache.json"
    result = get_weather("Shimla", api_key="", cache_path=cache_file)
    assert result["source"] == "open-meteo"
    assert result["city"] == "Shimla, India"
    assert result["temp_c"] == 9.4
    assert result["is_rainy"] is True
    assert result["condition"] == "slight rain"


def test_is_closed_footwear_uses_tags_not_filename():
    """Verify is_closed_footwear ignores image paths and summer season shortcuts."""
    assert is_closed_footwear({"image_path": "open_sandal.jpg", "fabric": "leather", "season": "summer"}) is True
    assert is_closed_footwear({"image_path": "boot.jpg", "fabric": "sandal", "season": "all-season"}) is False
    assert is_closed_footwear({"image_path": "shoe.jpg", "fabric": "canvas", "season": "summer"}) is True


def test_weather_rules_cold_warm_hot_and_grammar():
    """Verify cold requires jacket, warm >24C avoids jackets/wool, and reason grammar is clean."""
    wardrobe = _make_sample_wardrobe()
    today = date(2026, 12, 3)

    cold_dry = recommend_outfits(
        wardrobe,
        {"temp_c": 12.0, "condition": "clear", "is_rainy": False},
        event="formal",
        today_date=today,
    )
    assert "a jacket was selected" in cold_dry["outfits"][0]["reason"]

    cold_rain = recommend_outfits(
        wardrobe,
        {"temp_c": 12.0, "condition": "rain", "is_rainy": True},
        event="formal",
        today_date=today,
    )
    assert "a jacket and closed shoes were selected" in cold_rain["outfits"][0]["reason"]
    shoes = [it for it in cold_rain["outfits"][0]["items"] if it["type"] == "footwear"]
    assert len(shoes) == 1 and is_closed_footwear(shoes[0])

    # Warm weather (>24 C): winter/wool discouraged and optional jacket avoided
    warm = recommend_outfits(
        wardrobe,
        {"temp_c": 26.0, "condition": "clear", "is_rainy": False},
        event="casual",
        today_date=today,
    )
    warm_items = warm["outfits"][0]["items"]
    assert all(it["type"] != "jacket" for it in warm_items)
    assert all(it["season"] != "winter" and it["fabric"] != "wool" for it in warm_items)

    # Hot weather (>=28 C)
    hot = recommend_outfits(
        wardrobe,
        {"temp_c": 35.0, "condition": "clear", "is_rainy": False},
        event="casual",
        today_date=today,
    )
    hot_items = hot["outfits"][0]["items"]
    assert all(it["type"] != "jacket" for it in hot_items)
    assert all(it["fabric"] != "wool" for it in hot_items)


def test_repeat_penalty_yesterday_never_first():
    """Verify an outfit worn yesterday cannot rank #1 when alternatives exist."""
    wardrobe = _make_sample_wardrobe()
    today = date(2026, 12, 3)
    weather = {"temp_c": 22.0, "condition": "clear", "is_rainy": False}

    first_run = recommend_outfits(wardrobe, weather, event="formal", today_date=today)
    best_ids = sorted(first_run["outfits"][0]["item_ids"])

    yesterday = (today - timedelta(days=1)).isoformat()
    second_run = recommend_outfits(
        wardrobe,
        weather,
        event="formal",
        outfit_history=[{"date": yesterday, "item_ids": best_ids}],
        today_date=today,
    )
    assert sorted(second_run["outfits"][0]["item_ids"]) != best_ids


def test_diversity_suitability_and_scipy_crosscheck():
    """Verify top-3 differ by >=2 items, suitability scores are ordered, and SciPy matches Rank 1."""
    wardrobe = _make_sample_wardrobe()
    today = date(2026, 12, 3)
    weather = {"temp_c": 14.0, "condition": "rain", "is_rainy": True}

    pulp_res = recommend_outfits(wardrobe, weather, event="formal", today_date=today)
    scipy_res = solve_best_outfit_scipy(wardrobe, weather, event="formal", today_date=today)

    assert sorted(pulp_res["outfits"][0]["item_ids"]) == scipy_res["item_ids"]
    assert pulp_res["outfits"][0]["objective"] == pytest.approx(scipy_res["objective"], abs=1e-3)

    # Top-3 diversity: each pair of outfits differs in at least 2 items
    sets = [set(o["item_ids"]) for o in pulp_res["outfits"]]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            changed = len(sets[i] - sets[j])
            assert changed >= 2

    # Relative suitability scores must be strictly descending across ranks
    suits = [o["suitability_score"] for o in pulp_res["outfits"]]
    assert suits == sorted(suits, reverse=True)
    assert len(set(suits)) == len(suits)

    no_bottoms = [it for it in wardrobe if it["type"] != "bottom"]
    err_res = recommend_outfits(no_bottoms, weather, event="casual")
    assert err_res["outfits"] == []
    assert "bottom" in err_res["missing_categories"]


def test_preference_bonus_and_50_item_speed():
    """Verify 5-star ratings boost score and 50-item wardrobe solves well within 10s."""
    item_b, pair_b = compute_preference_tables([{"item_ids": [1, 6], "stars": 5}])
    assert score_outfit_preference([1, 6], item_b, pair_b) > 0.0

    wardrobe = []
    for idx in range(1, 51):
        t = "top" if idx <= 20 else ("bottom" if idx <= 32 else ("footwear" if idx <= 42 else "jacket"))
        wardrobe.append(
            {
                "item_id": idx,
                "type": t,
                "color": ["black", "white", "navy", "blue", "grey"][idx % 5],
                "season": "all-season",
                "occasion": ["casual", "college", "formal", "party"][idx % 4],
                "fabric": "leather" if t == "footwear" else ("wool" if t == "jacket" else "cotton"),
                "pattern": "plain",
                "is_neutral": True,
            }
        )

    res = recommend_outfits(
        wardrobe,
        {"temp_c": 20.0, "condition": "clear", "is_rainy": False},
        event="casual",
    )
    assert len(res["outfits"]) == 3
    assert res["elapsed_seconds"] <= 10.0
