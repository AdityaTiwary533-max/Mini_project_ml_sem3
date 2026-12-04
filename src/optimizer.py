"""Linear outfit optimization using PuLP MILP with SciPy MILP cross-check."""

from datetime import date, datetime
import time
from typing import Callable

import numpy as np
import pulp
from scipy.optimize import Bounds, LinearConstraint, milp

from config.settings import (
    COLD_TEMP_THRESHOLD_C,
    HOT_TEMP_THRESHOLD_C,
    REPEAT_WINDOW_DAYS,
    WARM_TEMP_THRESHOLD_C,
)
from src.preference import compute_preference_tables, score_outfit_preference

EVENT_ALLOWED_OCCASIONS = {
    "casual": {"casual", "college", "party"},
    "college": {"college", "casual"},
    "party": {"party", "casual", "formal", "wedding"},
    "formal": {"formal", "interview", "wedding"},
    "interview": {"interview", "formal"},
    "wedding": {"wedding", "formal", "party"},
}

OPEN_FOOTWEAR_TAGS = ("sandal", "flip", "slipper", "open")
HEAVY_FABRICS = {"wool", "fleece", "velvet"}
LIGHT_FABRICS = {"cotton", "linen", "silk", "rayon"}
NEUTRAL_COLORS = {"black", "white", "grey", "beige", "navy", "brown"}


def default_pair_compatibility(item_a: dict, item_b: dict) -> float:
    """Explainable heuristic match score (0-1) used if LightGBM model is not supplied."""
    score = 0.50
    c1 = str(item_a.get("color", "")).lower()
    c2 = str(item_b.get("color", "")).lower()
    if c1 in NEUTRAL_COLORS or c2 in NEUTRAL_COLORS:
        score += 0.22
    elif c1 != c2:
        score += 0.08
    if item_a.get("pattern") == "plain" or item_b.get("pattern") == "plain":
        score += 0.14
    if item_a.get("occasion") == item_b.get("occasion"):
        score += 0.10
    return float(max(0.0, min(1.0, score)))


def is_closed_footwear(item: dict) -> bool:
    """Determine if footwear is closed-toe using only user-confirmed tags (no file paths)."""
    if "is_closed" in item and item["is_closed"] is not None:
        return bool(item["is_closed"])

    style = str(item.get("footwear_style", "")).lower()
    if style == "open":
        return False
    if style == "closed":
        return True

    fabric = str(item.get("fabric", "")).lower()
    if any(tag in fabric for tag in OPEN_FOOTWEAR_TAGS):
        return False
    return True


def _weather_fit_score(
    item: dict,
    temp_c: float,
    is_rainy: bool,
    cold_threshold: float,
    warm_threshold: float,
    hot_threshold: float,
) -> float:
    """Score how well a single item matches temperature and rain conditions."""
    season = str(item.get("season", "all-season")).lower()
    fabric = str(item.get("fabric", "cotton")).lower()
    item_type = str(item.get("type", "top")).lower()
    score = 0.0

    if temp_c < cold_threshold:
        if item_type == "jacket" or season == "winter" or fabric in HEAVY_FABRICS:
            score += 0.65
        elif season == "summer":
            score -= 0.45
    elif temp_c >= hot_threshold:
        if season == "summer" or fabric in LIGHT_FABRICS:
            score += 0.65
        if item_type == "jacket" or season == "winter" or fabric in HEAVY_FABRICS:
            score -= 1.25
    elif temp_c > warm_threshold:
        # Warm weather (>24 C): discourage winter/heavy pieces and jackets
        if season == "summer" or fabric in LIGHT_FABRICS:
            score += 0.45
        if item_type == "jacket" or season == "winter" or fabric in HEAVY_FABRICS:
            score -= 0.90
    else:
        if season == "all-season":
            score += 0.25

    if is_rainy:
        if item_type == "footwear":
            score += 0.70 if is_closed_footwear(item) else -1.50
        elif season == "rainy" or fabric in {"polyester", "leather", "rubber"}:
            score += 0.35

    return score


def _event_fit_score(item: dict, event: str) -> float:
    """Score occasion match for the selected event."""
    occ = str(item.get("occasion", "casual")).lower()
    ev = event.lower()
    if occ == ev:
        return 0.65
    if occ in EVENT_ALLOWED_OCCASIONS.get(ev, {ev}):
        return 0.30
    return -0.75


def _parse_date(date_val: str | date | None) -> date | None:
    if isinstance(date_val, date):
        return date_val
    if not date_val:
        return None
    try:
        return datetime.fromisoformat(str(date_val)[:10]).date()
    except ValueError:
        return None


def _compute_repeat_penalties(
    outfit_history: list[dict],
    today: date,
    window_days: int = REPEAT_WINDOW_DAYS,
) -> tuple[dict[int, float], dict[tuple[int, int], float], list[set[int]]]:
    """Compute item penalties, pair penalties, and yesterday's exact item sets."""
    item_pen: dict[int, float] = {}
    pair_pen: dict[tuple[int, int], float] = {}
    yesterday_sets: list[set[int]] = []

    for entry in outfit_history:
        worn_dt = _parse_date(entry.get("date"))
        if worn_dt is None:
            continue
        days_ago = (today - worn_dt).days
        if days_ago < 0 or days_ago > window_days:
            continue

        decay = (window_days + 1 - days_ago) / float(window_days)
        ids = sorted({int(i) for i in entry.get("item_ids", [])})
        if days_ago <= 1 and ids:
            yesterday_sets.append(set(ids))

        for iid in ids:
            item_pen[iid] = max(item_pen.get(iid, 0.0), 1.4 * decay)
        for idx_a in range(len(ids)):
            for idx_b in range(idx_a + 1, len(ids)):
                key = (ids[idx_a], ids[idx_b])
                base = 12.0 if days_ago <= 1 else 5.0 * decay
                pair_pen[key] = max(pair_pen.get(key, 0.0), base)

    return item_pen, pair_pen, yesterday_sets


def _build_problem_data(
    items: list[dict],
    weather: dict,
    event: str,
    outfit_history: list[dict],
    rated_outfits: list[dict],
    pair_match_fn: Callable[[dict, dict], float] | None,
    cold_threshold: float,
    warm_threshold: float,
    hot_threshold: float,
    today: date,
) -> dict:
    """Prepare eligible variables, linear objective weights, and constraints."""
    tops = [it for it in items if it.get("type") == "top"]
    bottoms = [it for it in items if it.get("type") == "bottom"]
    footwear = [it for it in items if it.get("type") == "footwear"]
    jackets = [it for it in items if it.get("type") == "jacket"]

    missing = []
    if not tops:
        missing.append("top")
    if not bottoms:
        missing.append("bottom")
    if missing:
        return {"missing_categories": missing, "warnings": []}

    temp_c = float(weather.get("temp_c", 22.0))
    is_rainy = bool(weather.get("is_rainy", False))
    warnings = []

    match_fn = pair_match_fn or default_pair_compatibility
    item_bonuses, pair_bonuses = compute_preference_tables(rated_outfits)
    item_pen, pair_pen, yesterday_sets = _compute_repeat_penalties(outfit_history, today)

    allowed_occ = EVENT_ALLOWED_OCCASIONS.get(event.lower(), {event.lower()})

    def _is_light(it: dict) -> bool:
        return (
            str(it.get("season", "")).lower() != "winter"
            and str(it.get("fabric", "")).lower() not in HEAVY_FABRICS
        )

    cand_tops = [t for t in tops if str(t.get("occasion", "")).lower() in allowed_occ]
    if not cand_tops:
        cand_tops = tops
        warnings.append(f"No '{event}' tops found; using available tops.")

    cand_bottoms = [b for b in bottoms if str(b.get("occasion", "")).lower() in allowed_occ]
    if not cand_bottoms:
        cand_bottoms = bottoms
        warnings.append(f"No '{event}' bottoms found; using available bottoms.")

    if temp_c >= hot_threshold:
        light_tops = [t for t in cand_tops if _is_light(t)]
        light_bottoms = [b for b in cand_bottoms if _is_light(b)]
        if light_tops:
            cand_tops = light_tops
        if light_bottoms:
            cand_bottoms = light_bottoms

    cand_footwear = list(footwear)
    if is_rainy and cand_footwear:
        closed_shoes = [f for f in cand_footwear if is_closed_footwear(f)]
        if closed_shoes:
            cand_footwear = closed_shoes
        else:
            warnings.append("Rainy weather, but no closed footwear found in wardrobe.")

    formal_shoes = [f for f in cand_footwear if str(f.get("occasion", "")).lower() in allowed_occ]
    if formal_shoes:
        cand_footwear = formal_shoes

    jacket_mandatory = temp_c < cold_threshold and len(jackets) > 0
    if temp_c < cold_threshold and not jackets:
        warnings.append(f"Cold weather ({temp_c} C), but no jacket found in wardrobe.")

    if temp_c >= hot_threshold:
        cand_jackets = []
    else:
        cand_jackets = [j for j in jackets if str(j.get("occasion", "")).lower() in allowed_occ]
        if not cand_jackets:
            cand_jackets = list(jackets)

    variables = []
    pair_indices = []
    footwear_indices = []
    jacket_indices = []

    for top in cand_tops:
        for bottom in cand_bottoms:
            tid, bid = int(top["item_id"]), int(bottom["item_id"])
            pkey = (min(tid, bid), max(tid, bid))
            match_val = float(match_fn(top, bottom))
            w_fit = _weather_fit_score(
                top, temp_c, is_rainy, cold_threshold, warm_threshold, hot_threshold
            )
            w_fit += _weather_fit_score(
                bottom, temp_c, is_rainy, cold_threshold, warm_threshold, hot_threshold
            )
            e_fit = _event_fit_score(top, event) + _event_fit_score(bottom, event)
            pref = score_outfit_preference([tid, bid], item_bonuses, pair_bonuses)
            rep = pair_pen.get(pkey, 0.0) + 0.5 * (item_pen.get(tid, 0.0) + item_pen.get(bid, 0.0))

            obj_weight = (2.0 * match_val) + w_fit + e_fit + pref - rep
            idx = len(variables)
            variables.append(
                {
                    "kind": "pair",
                    "top": top,
                    "bottom": bottom,
                    "item_ids": {tid, bid},
                    "match_score": match_val,
                    "weight": float(obj_weight),
                    "repeat_penalty": float(rep),
                }
            )
            pair_indices.append(idx)

    for shoe in cand_footwear:
        fid = int(shoe["item_id"])
        avg_match = float(
            np.mean([match_fn(v["top"], shoe) for v in variables if v["kind"] == "pair"])
        )
        w_fit = _weather_fit_score(
            shoe, temp_c, is_rainy, cold_threshold, warm_threshold, hot_threshold
        )
        e_fit = _event_fit_score(shoe, event)
        pref = item_bonuses.get(fid, 0.0)
        rep = 0.35 * item_pen.get(fid, 0.0)
        obj_weight = 1.2 + (0.6 * avg_match) + w_fit + e_fit + pref - rep
        idx = len(variables)
        variables.append(
            {
                "kind": "footwear",
                "item": shoe,
                "item_ids": {fid},
                "weight": float(obj_weight),
                "repeat_penalty": float(rep),
            }
        )
        footwear_indices.append(idx)

    for jacket in cand_jackets:
        jid = int(jacket["item_id"])
        avg_match = float(
            np.mean([match_fn(v["top"], jacket) for v in variables if v["kind"] == "pair"])
        )
        w_fit = _weather_fit_score(
            jacket, temp_c, is_rainy, cold_threshold, warm_threshold, hot_threshold
        )
        e_fit = _event_fit_score(jacket, event)
        pref = item_bonuses.get(jid, 0.0)
        rep = 0.35 * item_pen.get(jid, 0.0)
        if temp_c < cold_threshold + 2.0:
            base_need = 0.8
        elif temp_c > warm_threshold:
            # Penalize optional jackets in warm weather (>24 C)
            base_need = -1.2
        else:
            base_need = -0.35
        obj_weight = base_need + (0.5 * avg_match) + w_fit + e_fit + pref - rep
        idx = len(variables)
        variables.append(
            {
                "kind": "jacket",
                "item": jacket,
                "item_ids": {jid},
                "weight": float(obj_weight),
                "repeat_penalty": float(rep),
            }
        )
        jacket_indices.append(idx)

    yesterday_cuts = []
    for y_set in yesterday_sets:
        for p_idx in pair_indices:
            p_ids = variables[p_idx]["item_ids"]
            if not p_ids.issubset(y_set):
                continue
            rem = y_set - p_ids
            matching_shoes = [f_idx for f_idx in footwear_indices if variables[f_idx]["item_ids"].issubset(rem)]
            matching_jackets = [j_idx for j_idx in jacket_indices if variables[j_idx]["item_ids"].issubset(rem)]
            combo = [p_idx]
            if len(rem) == 0:
                yesterday_cuts.append(combo)
            elif len(rem) == 1 and (matching_shoes or matching_jackets):
                combo.extend(matching_shoes[:1] or matching_jackets[:1])
                yesterday_cuts.append(combo)
            elif len(rem) == 2 and matching_shoes and matching_jackets:
                combo.extend([matching_shoes[0], matching_jackets[0]])
                yesterday_cuts.append(combo)

    return {
        "missing_categories": [],
        "warnings": warnings,
        "variables": variables,
        "pair_indices": pair_indices,
        "footwear_indices": footwear_indices,
        "jacket_indices": jacket_indices,
        "jacket_mandatory": jacket_mandatory,
        "yesterday_cuts": yesterday_cuts,
    }


def _solve_pulp_once(
    problem_data: dict,
    no_good_cuts: list[list[int]],
    diversity_sets: list[set[int]] | None = None,
) -> tuple[list[int] | None, float]:
    """Solve one MILP pass with PuLP CBC applying no-good and diversity cuts."""
    variables = problem_data["variables"]
    n_vars = len(variables)
    prob = pulp.LpProblem("WardrobeOutfitOptimizer", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", cat="Binary") for i in range(n_vars)]

    prob += pulp.lpSum(variables[i]["weight"] * x[i] for i in range(n_vars))
    prob += pulp.lpSum(x[i] for i in problem_data["pair_indices"]) == 1

    if problem_data["footwear_indices"]:
        prob += pulp.lpSum(x[i] for i in problem_data["footwear_indices"]) <= 1
    if problem_data["jacket_indices"]:
        if problem_data["jacket_mandatory"]:
            prob += pulp.lpSum(x[i] for i in problem_data["jacket_indices"]) == 1
        else:
            prob += pulp.lpSum(x[i] for i in problem_data["jacket_indices"]) <= 1

    for cut_indices in no_good_cuts:
        cut_set = set(cut_indices)
        prob += (
            pulp.lpSum(x[i] for i in cut_set) - pulp.lpSum(x[i] for i in range(n_vars) if i not in cut_set)
            <= len(cut_set) - 1
        )

    # Diversity rule: differ from every previously chosen outfit in at least 2 items
    for prev_ids in diversity_sets or []:
        overlap_expr = pulp.lpSum(
            len(variables[i]["item_ids"] & prev_ids) * x[i]
            for i in range(n_vars)
            if variables[i]["item_ids"] & prev_ids
        )
        prob += overlap_expr <= max(0, len(prev_ids) - 2)

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        return None, 0.0

    active = [i for i in range(n_vars) if (pulp.value(x[i]) or 0.0) > 0.5]
    obj_val = float(pulp.value(prob.objective) or 0.0)
    return active, obj_val


def solve_best_outfit_scipy(
    items: list[dict],
    weather: dict,
    event: str = "casual",
    outfit_history: list[dict] | None = None,
    rated_outfits: list[dict] | None = None,
    pair_match_fn: Callable[[dict, dict], float] | None = None,
    cold_threshold: float = COLD_TEMP_THRESHOLD_C,
    warm_threshold: float = WARM_TEMP_THRESHOLD_C,
    hot_threshold: float = HOT_TEMP_THRESHOLD_C,
    today_date: date | None = None,
) -> dict:
    """Cross-check the best outfit using scipy.optimize.milp on the exact same linear model."""
    today = today_date or datetime.now().date()
    pdata = _build_problem_data(
        items,
        weather,
        event,
        outfit_history or [],
        rated_outfits or [],
        pair_match_fn,
        cold_threshold,
        warm_threshold,
        hot_threshold,
        today,
    )
    if pdata["missing_categories"]:
        return {"item_ids": [], "objective": None, "missing_categories": pdata["missing_categories"]}

    variables = pdata["variables"]
    n_vars = len(variables)
    c = np.array([-v["weight"] for v in variables], dtype=float)
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    rows = []
    lbs = []
    ubs = []

    row_pair = np.zeros(n_vars)
    row_pair[pdata["pair_indices"]] = 1.0
    rows.append(row_pair)
    lbs.append(1.0)
    ubs.append(1.0)

    if pdata["footwear_indices"]:
        row_f = np.zeros(n_vars)
        row_f[pdata["footwear_indices"]] = 1.0
        rows.append(row_f)
        lbs.append(0.0)
        ubs.append(1.0)

    if pdata["jacket_indices"]:
        row_j = np.zeros(n_vars)
        row_j[pdata["jacket_indices"]] = 1.0
        rows.append(row_j)
        lbs.append(1.0 if pdata["jacket_mandatory"] else 0.0)
        ubs.append(1.0)

    has_alt = False
    if pdata["yesterday_cuts"]:
        for cut in pdata["yesterday_cuts"]:
            cut_set = set(cut)
            row_cut = np.array([1.0 if i in cut_set else -1.0 for i in range(n_vars)])
            rows.append(row_cut)
            lbs.append(-np.inf)
            ubs.append(float(len(cut_set) - 1))
        has_alt = True

    constraints = LinearConstraint(np.vstack(rows), lbs, ubs)
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success and has_alt:
        base_rows = rows[: len(rows) - len(pdata["yesterday_cuts"])]
        base_lbs = lbs[: len(lbs) - len(pdata["yesterday_cuts"])]
        base_ubs = ubs[: len(ubs) - len(pdata["yesterday_cuts"])]
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(np.vstack(base_rows), base_lbs, base_ubs),
        )

    if not res.success:
        return {"item_ids": [], "objective": None}

    active = [i for i, val in enumerate(res.x) if val > 0.5]
    chosen_ids = sorted({iid for idx in active for iid in variables[idx]["item_ids"]})
    return {
        "item_ids": chosen_ids,
        "objective": round(float(-res.fun), 4),
    }


def _format_reason(
    weather: dict,
    event: str,
    selected_items: list[dict],
    cold_threshold: float,
    hot_threshold: float,
    was_repeated_penalized: bool,
) -> str:
    """Create a clear, grammatically accurate one-line explanation for the outfit."""
    temp_c = float(weather.get("temp_c", 22.0))
    is_rainy = bool(weather.get("is_rainy", False))
    has_jacket = any(it.get("type") == "jacket" for it in selected_items)
    has_shoe = any(it.get("type") == "footwear" for it in selected_items)

    prefix = f"{temp_c:.0f} C and rainy" if is_rainy else f"{temp_c:.0f} C"

    additions = []
    if temp_c < cold_threshold and has_jacket:
        additions.append("a jacket")
    if is_rainy and has_shoe:
        additions.append("closed shoes")
    if temp_c >= hot_threshold:
        additions.append("breathable light pieces")

    if len(additions) == 1:
        verb = "were" if additions[0].endswith("pieces") else "was"
        detail = f"{additions[0]} {verb} selected"
    elif len(additions) >= 2:
        detail = " and ".join(additions) + " were selected"
    else:
        detail = f"balanced colors fit your {event} event"

    if was_repeated_penalized:
        detail += " (recent wear penalized)"
    return f"{prefix}, so {detail}."


def _compute_objective_bounds(problem_data: dict) -> tuple[float, float]:
    """Estimate achievable min and max objective values across valid wardrobe options."""
    variables = problem_data["variables"]
    pair_weights = [variables[i]["weight"] for i in problem_data["pair_indices"]]
    min_obj = min(pair_weights)
    max_obj = max(pair_weights)

    if problem_data["footwear_indices"]:
        shoe_w = [variables[i]["weight"] for i in problem_data["footwear_indices"]]
        min_obj += min(0.0, min(shoe_w))
        max_obj += max(0.0, max(shoe_w))

    if problem_data["jacket_indices"]:
        jack_w = [variables[i]["weight"] for i in problem_data["jacket_indices"]]
        if problem_data["jacket_mandatory"]:
            min_obj += min(jack_w)
            max_obj += max(jack_w)
        else:
            min_obj += min(0.0, min(jack_w))
            max_obj += max(0.0, max(jack_w))

    return float(min_obj), float(max_obj)


def _relative_suitability_scores(raw_objectives: list[float], min_obj: float, max_obj: float) -> list[int]:
    """Normalize top-k objectives relative to the wardrobe range into distinct 0-100% scores."""
    if not raw_objectives:
        return []
    span = max(1e-6, max_obj - min_obj)
    best = raw_objectives[0]
    worst_top = raw_objectives[-1]
    top_span = max(1e-6, best - worst_top)

    scores = []
    for rank_idx, obj in enumerate(raw_objectives):
        # Blend global wardrobe position (70%) with relative rank gap (30%) so rank 1..3 are clear
        global_norm = max(0.0, min(1.0, (obj - min_obj) / span))
        if len(raw_objectives) > 1 and (best - worst_top) > 1e-4:
            local_norm = (obj - worst_top) / top_span
            pct = 55.0 + 30.0 * global_norm + 12.0 * local_norm - rank_idx * 1.5
        else:
            pct = 60.0 + 35.0 * global_norm - rank_idx * 4.0
        scores.append(int(round(max(15.0, min(98.0, pct)))))

    # Enforce strict non-increasing display across ranks
    for i in range(1, len(scores)):
        if scores[i] >= scores[i - 1]:
            scores[i] = max(15, scores[i - 1] - 1)
    return scores


def recommend_outfits(
    items: list[dict],
    weather: dict,
    event: str = "casual",
    outfit_history: list[dict] | None = None,
    rated_outfits: list[dict] | None = None,
    pair_match_fn: Callable[[dict, dict], float] | None = None,
    cold_threshold: float = COLD_TEMP_THRESHOLD_C,
    warm_threshold: float = WARM_TEMP_THRESHOLD_C,
    hot_threshold: float = HOT_TEMP_THRESHOLD_C,
    today_date: date | None = None,
    top_k: int = 3,
) -> dict:
    """Return top-k diverse outfits via PuLP MILP + diversity/no-good cuts."""
    t0 = time.perf_counter()
    today = today_date or datetime.now().date()
    pdata = _build_problem_data(
        items,
        weather,
        event,
        outfit_history or [],
        rated_outfits or [],
        pair_match_fn,
        cold_threshold,
        warm_threshold,
        hot_threshold,
        today,
    )

    if pdata["missing_categories"]:
        missing_str = ", ".join(pdata["missing_categories"])
        return {
            "outfits": [],
            "missing_categories": pdata["missing_categories"],
            "warnings": pdata["warnings"],
            "error": (
                f"Your wardrobe is missing required category: {missing_str}. "
                "Please upload at least 1 top and 1 bottom."
            ),
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        }

    variables = pdata["variables"]
    active_cuts: list[list[int]] = list(pdata["yesterday_cuts"])
    chosen_sets: list[set[int]] = []
    raw_outfits = []

    for rank in range(1, top_k + 1):
        active_indices, obj_val = _solve_pulp_once(pdata, active_cuts, diversity_sets=chosen_sets)
        if active_indices is None and rank == 1 and pdata["yesterday_cuts"]:
            active_cuts = []
            active_indices, obj_val = _solve_pulp_once(pdata, active_cuts, diversity_sets=chosen_sets)
        # Fall back to canonical no-good cut on small wardrobes if 2-item diversity is infeasible
        if active_indices is None and chosen_sets:
            active_indices, obj_val = _solve_pulp_once(pdata, active_cuts, diversity_sets=[])
            if active_indices is not None:
                pdata["warnings"].append(
                    f"Small wardrobe: Outfit #{rank} relaxes the 2-item diversity rule."
                )
        if active_indices is None:
            break

        active_cuts.append(active_indices)
        chosen_items = []
        repeat_pen = 0.0
        for idx in active_indices:
            v = variables[idx]
            repeat_pen += v["repeat_penalty"]
            if v["kind"] == "pair":
                chosen_items.extend([v["top"], v["bottom"]])
            else:
                chosen_items.append(v["item"])

        id_set = {int(it["item_id"]) for it in chosen_items}
        chosen_sets.append(id_set)
        reason = _format_reason(
            weather,
            event,
            chosen_items,
            cold_threshold,
            hot_threshold,
            repeat_pen > 0.1,
        )
        raw_outfits.append(
            {
                "rank": rank,
                "items": chosen_items,
                "item_ids": [int(it["item_id"]) for it in chosen_items],
                "objective": round(obj_val, 4),
                "reason": reason,
            }
        )

    min_obj, max_obj = _compute_objective_bounds(pdata)
    suitability_list = _relative_suitability_scores(
        [o["objective"] for o in raw_outfits], min_obj, max_obj
    )
    for outfit, suit in zip(raw_outfits, suitability_list):
        outfit["suitability_score"] = suit
        outfit["score"] = round(suit / 100.0, 4)

    return {
        "outfits": raw_outfits,
        "missing_categories": [],
        "warnings": pdata["warnings"],
        "error": None if raw_outfits else "Could not find a valid outfit under current constraints.",
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }
