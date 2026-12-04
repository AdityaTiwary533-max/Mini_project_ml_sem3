"""User preference scoring from 1-5 star outfit ratings."""

from collections import defaultdict
from itertools import combinations


# Map 1-5 star ratings to small bounded preference adjustments
STAR_SCORE_MAP = {
    5: 0.12,
    4: 0.06,
    3: 0.00,
    2: -0.05,
    1: -0.10,
}


def compute_preference_tables(
    rated_outfits: list[dict],
) -> tuple[dict[int, float], dict[tuple[int, int], float]]:
    """Compute average per-item and per-pair bonuses from 1-5 star outfit ratings."""
    item_acc: dict[int, list[float]] = defaultdict(list)
    pair_acc: dict[tuple[int, int], list[float]] = defaultdict(list)

    for entry in rated_outfits:
        stars = int(entry.get("stars", 3))
        delta = STAR_SCORE_MAP.get(stars, 0.0)
        item_ids = sorted({int(i) for i in entry.get("item_ids", [])})

        for iid in item_ids:
            item_acc[iid].append(delta)
        for a, b in combinations(item_ids, 2):
            pair_acc[(a, b)].append(delta)

    item_bonuses = {
        iid: float(max(-0.12, min(0.15, sum(vals) / len(vals))))
        for iid, vals in item_acc.items()
    }
    pair_bonuses = {
        pair: float(max(-0.12, min(0.15, sum(vals) / len(vals))))
        for pair, vals in pair_acc.items()
    }
    return item_bonuses, pair_bonuses


def score_outfit_preference(
    item_ids: list[int],
    item_bonuses: dict[int, float],
    pair_bonuses: dict[tuple[int, int], float],
) -> float:
    """Compute bounded total preference bonus for a candidate outfit."""
    unique_ids = sorted({int(i) for i in item_ids})
    total = sum(item_bonuses.get(iid, 0.0) for iid in unique_ids)
    for a, b in combinations(unique_ids, 2):
        total += pair_bonuses.get((a, b), 0.0)
    return float(max(-0.25, min(0.35, total)))
