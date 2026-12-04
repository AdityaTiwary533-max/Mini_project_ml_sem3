"""Handcrafted, explainable color, texture, and tag feature extraction."""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from config.settings import (
    CLOTHING_TYPES,
    OCCASIONS,
    RANDOM_SEED,
    SEASONS,
)
from src.preprocess import preprocess_image

NEUTRAL_COLORS = {"black", "white", "grey", "beige", "navy", "brown"}

# Compact RGB prototypes used only for readable fallback if needed; primary naming uses HSV
FORMALITY_MAP = {
    "casual": 0.2,
    "college": 0.35,
    "party": 0.65,
    "formal": 0.85,
    "interview": 0.95,
    "wedding": 1.0,
}


def rgb_to_hsv_readable(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert RGB (0-255) to human-readable HSV: H (0-360), S (0-1), V (0-1)."""
    arr = np.uint8([[list(rgb)]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[0][0]
    h_deg = float(hsv[0]) * 2.0
    s_norm = float(hsv[1]) / 255.0
    v_norm = float(hsv[2]) / 255.0
    return round(h_deg, 1), round(s_norm, 3), round(v_norm, 3)


def map_hsv_to_color_name(h_deg: float, s_norm: float, v_norm: float) -> Tuple[str, bool]:
    """Map HSV values to a simple color name and whether the color is neutral."""
    # Very dark or very bright low-saturation tones are neutrals first
    if v_norm < 0.20:
        return "black", True
    if s_norm < 0.16:
        if v_norm > 0.80:
            return "white", True
        return "grey", True
    if s_norm < 0.32 and 20.0 <= h_deg <= 55.0 and v_norm > 0.65:
        return "beige", True

    if h_deg < 15.0 or h_deg >= 340.0:
        return "red", False
    if h_deg < 42.0:
        if v_norm < 0.55:
            return "brown", True
        return "orange", False
    if h_deg < 68.0:
        return "yellow", False
    if h_deg < 165.0:
        return "green", False
    if h_deg < 255.0:
        if v_norm < 0.42:
            return "navy", True
        return "blue", False
    if h_deg < 295.0:
        return "purple", False
    return "pink", False


def extract_dominant_color(image_rgb: np.ndarray, fg_mask: np.ndarray) -> dict:
    """Use KMeans (k=3) on foreground pixels to find the dominant color and HSV."""
    fg_pixels = image_rgb[fg_mask > 0]
    if len(fg_pixels) < 25:
        fg_pixels = image_rgb.reshape(-1, 3)

    # Subsample deterministically so KMeans stays fast on large batches
    if len(fg_pixels) > 3000:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(len(fg_pixels), size=3000, replace=False)
        fg_pixels = fg_pixels[idx]

    n_clusters = min(3, len(np.unique(fg_pixels, axis=0)))
    if n_clusters <= 1:
        center = np.mean(fg_pixels, axis=0)
    else:
        km = KMeans(n_clusters=n_clusters, n_init=5, random_state=RANDOM_SEED)
        labels = km.fit_predict(fg_pixels.astype(np.float32))
        counts = np.bincount(labels)
        center = km.cluster_centers_[int(np.argmax(counts))]

    dom_rgb = tuple(int(np.clip(round(c), 0, 255)) for c in center)
    h_deg, s_norm, v_norm = rgb_to_hsv_readable(dom_rgb)
    color_name, is_neutral = map_hsv_to_color_name(h_deg, s_norm, v_norm)

    return {
        "rgb": list(dom_rgb),
        "hsv": [h_deg, s_norm, v_norm],
        "color_name": color_name,
        "is_neutral": bool(is_neutral),
    }


def extract_texture_features(image_rgb: np.ndarray, fg_mask: np.ndarray) -> dict:
    """Measure edge density and pixel variance to label plain vs patterned items."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask_bool = fg_mask > 0
    if int(np.sum(mask_bool)) < 25:
        mask_bool = np.ones_like(gray, dtype=bool)

    edges = cv2.Canny(gray, threshold1=80, threshold2=160)
    edge_density = float(np.mean(edges[mask_bool] > 0))

    fg_norm = gray[mask_bool].astype(np.float32) / 255.0
    pixel_variance = float(np.var(fg_norm))
    pixel_std = float(np.std(fg_norm))

    pattern = "patterned" if (edge_density > 0.12 or pixel_std > 0.22) else "plain"
    return {
        "edge_density": round(edge_density, 4),
        "pixel_variance": round(pixel_variance, 4),
        "pattern": pattern,
    }


def build_feature_vector(
    color_info: dict,
    texture_info: dict,
    item_type: str = "top",
    season: str = "all-season",
    occasion: str = "casual",
) -> list[float]:
    """Combine handcrafted color, texture, and tag attributes into one fixed vector."""
    r, g, b = [c / 255.0 for c in color_info["rgb"]]
    h_deg, s_norm, v_norm = color_info["hsv"]
    h_norm = h_deg / 360.0

    type_vec = [1.0 if item_type == t else 0.0 for t in CLOTHING_TYPES]
    season_vec = [1.0 if season == s else 0.0 for s in SEASONS]
    occasion_vec = [1.0 if occasion == o else 0.0 for o in OCCASIONS]

    vec = [
        round(r, 4),
        round(g, 4),
        round(b, 4),
        round(h_norm, 4),
        round(s_norm, 4),
        round(v_norm, 4),
        1.0 if color_info["is_neutral"] else 0.0,
        float(texture_info["edge_density"]),
        float(texture_info["pixel_variance"]),
        1.0 if texture_info["pattern"] == "patterned" else 0.0,
        FORMALITY_MAP.get(occasion, 0.2),
        *type_vec,
        *season_vec,
        *occasion_vec,
    ]
    return vec


def infer_default_tags(color_info: dict, texture_info: dict, item_type: str) -> dict:
    """Suggest sensible starter tags (editable by user on the Upload page)."""
    color = color_info["color_name"]
    pattern = texture_info["pattern"]

    if item_type == "jacket":
        season = "winter"
        fabric = "wool" if color in {"black", "grey", "brown", "navy"} else "polyester"
    elif color in {"white", "yellow", "pink", "beige"}:
        season = "summer"
        fabric = "cotton"
    else:
        season = "all-season"
        fabric = "denim" if (item_type == "bottom" and color in {"blue", "navy"}) else "cotton"

    if item_type == "footwear" and color in {"black", "brown"}:
        occasion = "formal"
        fabric = "leather"
    elif color_info["is_neutral"] and pattern == "plain":
        occasion = "college"
    elif pattern == "patterned":
        occasion = "party"
    else:
        occasion = "casual"

    return {
        "type": item_type if item_type in CLOTHING_TYPES else "top",
        "color": color,
        "pattern": pattern,
        "season": season,
        "occasion": occasion,
        "fabric": fabric,
    }


def extract_item_features(
    image_path: str | Path,
    item_type: str = "top",
    season: str | None = None,
    occasion: str | None = None,
) -> dict:
    """Preprocess an image and return all handcrafted features and suggested tags."""
    prep = preprocess_image(image_path)
    color_info = extract_dominant_color(prep["rgb"], prep["mask"])
    texture_info = extract_texture_features(prep["rgb"], prep["mask"])
    tags = infer_default_tags(color_info, texture_info, item_type)

    if season:
        tags["season"] = season
    if occasion:
        tags["occasion"] = occasion

    feature_vec = build_feature_vector(
        color_info,
        texture_info,
        item_type=tags["type"],
        season=tags["season"],
        occasion=tags["occasion"],
    )

    return {
        "color_info": color_info,
        "texture_info": texture_info,
        "tags": tags,
        "feature_vector": feature_vec,
        "preprocess_method": prep["method"],
        "fashion_mnist_28x28": prep["fashion_mnist_28x28"],
    }
