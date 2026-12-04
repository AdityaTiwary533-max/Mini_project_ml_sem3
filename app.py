"""Streamlit web application for Personalized Wardrobe Optimization (Project 100)."""

from datetime import datetime
from pathlib import Path
import sys
import uuid

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    CLOTHING_TYPES,
    EVENTS,
    FABRICS,
    OCCASIONS,
    SEASONS,
    WARDROBE_IMAGES_DIR,
    ensure_directories,
    get_secret,
)
from src import db
from src.calendar_client import fetch_today_calendar_event
from src.classifier import load_type_classifier, predict_clothing_type
from src.compatibility import (
    build_cached_pair_scorer,
    load_match_model,
)
from src.features import (
    NEUTRAL_COLORS,
    build_feature_vector,
    extract_item_features,
)
from src.optimizer import (
    default_pair_compatibility,
    recommend_outfits,
)
from src.preprocess import preprocess_image
from src.weather import get_weather

STANDARD_COLORS = [
    "black",
    "white",
    "grey",
    "beige",
    "brown",
    "navy",
    "blue",
    "red",
    "orange",
    "yellow",
    "green",
    "purple",
    "pink",
]

COLOR_HEX_MAP = {
    "black": "#111827",
    "white": "#F9FAFB",
    "grey": "#9CA3AF",
    "beige": "#E5D3B3",
    "brown": "#78350F",
    "navy": "#1E3A8A",
    "blue": "#3B82F6",
    "red": "#DC2626",
    "orange": "#EA580C",
    "yellow": "#EAB308",
    "green": "#16A34A",
    "purple": "#9333EA",
    "pink": "#EC4899",
}

st.set_page_config(
    page_title="ClosetIQ — Smart Wardrobe Stylist",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply clean, modern SaaS / fashion-tech web app styling."""
    st.markdown(
        """
        <style>
        .stAppDeployButton, #MainMenu {
            display: none !important;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.35rem 0 0 0;
            font-size: 0.96rem;
            color: #CBD5E1;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .pill {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
            margin-right: 0.28rem;
            margin-bottom: 0.25rem;
        }
        .pill-accent {
            background: #EFF6FF;
            color: #1D4ED8;
            border-color: #BFDBFE;
        }
        .color-dot {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            border: 1px solid #94A3B8;
            margin-right: 5px;
            vertical-align: middle;
        }
        .reason-box {
            background: #F8FAFC;
            border-left: 4px solid #2563EB;
            padding: 0.65rem 0.9rem;
            border-radius: 0 8px 8px 0;
            margin: 0.5rem 0 0.9rem 0;
            color: #1E293B;
            font-size: 0.95rem;
        }
        .weather-card {
            background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%);
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _load_models():
    """Load trained joblib models once across Streamlit reruns."""
    try:
        type_clf = load_type_classifier()
    except FileNotFoundError:
        type_clf = None
    match_clf = load_match_model()
    return type_clf, match_clf


def _active_openweather_key() -> str:
    """Resolve OpenWeather key from session state override, .env, or Streamlit secrets."""
    sess_key = str(st.session_state.get("openweather_api_key", "")).strip()
    if sess_key:
        return sess_key
    env_key = get_secret("OPENWEATHER_API_KEY")
    if env_key and env_key != "your_openweather_api_key_here":
        return env_key
    return ""


def _render_image_safe(image_path: str, caption: str, width: int | None = None) -> None:
    """Display an item photo cleanly with fallback text if a file was moved."""
    p = Path(image_path)
    if p.exists():
        if width:
            st.image(str(p), caption=caption, width=width)
        else:
            st.image(str(p), caption=caption, width="stretch")
    else:
        st.warning(f"Image missing for {caption}")


def _color_badge_html(color_name: str) -> str:
    hex_val = COLOR_HEX_MAP.get(color_name.lower(), "#94A3B8")
    return (
        f"<span class='pill'>"
        f"<span class='color-dot' style='background:{hex_val};'></span>{color_name}"
        f"</span>"
    )


@st.cache_data(ttl=300, show_spinner=False)
def _get_live_weather_cached(city_query: str, api_key: str) -> dict:
    """Cache live city weather for 5 minutes so changing dropdowns stays instant."""
    return get_weather(city_query, api_key=api_key if api_key else None)


def _weather_emoji(condition: str, is_rainy: bool) -> str:
    cond = (condition or "").lower()
    if is_rainy or any(word in cond for word in ("rain", "storm", "drizzle", "shower")):
        return "🌧️"
    if any(word in cond for word in ("cloud", "overcast", "mist", "haze", "fog")):
        return "⛅"
    if "snow" in cond or "cold" in cond:
        return "❄️"
    return "☀️"


def _render_weather_card(weather: dict, event: str | None = None) -> None:
    """Render a compact live/manual weather summary banner."""
    emoji = _weather_emoji(weather.get("condition", ""), bool(weather.get("is_rainy", False)))
    extras = []
    if weather.get("feels_like_c") is not None:
        extras.append(f"Feels like {weather['feels_like_c']}°C")
    if weather.get("humidity") is not None:
        extras.append(f"Humidity {weather['humidity']}%")
    if weather.get("wind_kmh") is not None:
        extras.append(f"Wind {weather['wind_kmh']} km/h")
    extra_str = f" · {' · '.join(extras)}" if extras else ""

    meta_parts = []
    if event:
        meta_parts.append(f"Event: <strong>{event.title()}</strong>")
    meta_parts.append(f"Source: <code>{weather.get('source')}</code>")
    meta_html = " · ".join(meta_parts)

    st.markdown(
        f"<div class='weather-card'>"
        f"<strong>{emoji} {weather.get('city')} — {weather.get('temp_c')}°C, "
        f"{str(weather.get('condition', 'clear')).title()}</strong>{extra_str}"
        f"<br><span style='font-size:0.82rem;color:#475569;'>{meta_html}</span></div>",
        unsafe_allow_html=True,
    )
    if weather.get("warning"):
        st.warning(weather["warning"])


def _save_uploaded_image(uploaded_file) -> Path:
    """Persist an uploaded photo into data/wardrobe_images/ safely."""
    WARDROBE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        suffix = ".jpg"
    unique_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{suffix}"
    target = WARDROBE_IMAGES_DIR / unique_name
    target.write_bytes(uploaded_file.getbuffer())
    return target


def _cleanup_orphan_file(image_path: str) -> None:
    """Delete an uncommitted uploaded photo from disk so no orphan files accumulate."""
    try:
        Path(image_path).unlink(missing_ok=True)
    except OSError:
        pass


def _render_top_header(items: list[dict], history: list[dict]) -> None:
    """Render modern website hero banner and live KPI bar."""
    rated_vals = [h["stars"] for h in history if h.get("stars")]
    avg_rating = f"{np.mean(rated_vals):.1f} / 5" if rated_vals else "No ratings yet"

    st.markdown(
        """
        <div class="hero-banner">
            <h1>ClosetIQ — Smart Wardrobe Stylist</h1>
            <p>AI-powered outfit planning from clothes you already own, tuned to live weather, occasion, and wear history.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    k1.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Closet Size</div>"
        f"<div class='kpi-value'>{len(items)} items</div></div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Outfits Logged</div>"
        f"<div class='kpi-value'>{len(history)}</div></div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>Satisfaction</div>"
        f"<div class='kpi-value'>{avg_rating}</div></div>",
        unsafe_allow_html=True,
    )
    st.write("")


def page_upload_wardrobe(type_clf) -> None:
    """Page 1: Upload wardrobe photos, inspect GrabCut + auto-tags, edit, filter, and manage."""
    st.subheader("1. Upload & Manage Your Wardrobe")
    st.caption(
        "Upload photos on a plain background. We isolate the garment with GrabCut, detect dominant color & texture, "
        "predict the type, and let you confirm or refine every tag."
    )

    st.session_state.setdefault("uploader_counter", 0)
    st.session_state.setdefault("staged_uploads", {})
    st.session_state.setdefault("saved_upload_keys", set())

    uploaded_files = st.file_uploader(
        "Drop or browse clothing photos (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"wardrobe_uploader_{st.session_state['uploader_counter']}",
    )

    if uploaded_files:
        for uf in uploaded_files:
            file_key = f"{uf.name}_{uf.size}"
            if (
                file_key in st.session_state["saved_upload_keys"]
                or file_key in st.session_state["staged_uploads"]
            ):
                continue

            saved_path = _save_uploaded_image(uf)
            try:
                if type_clf is not None:
                    pred = predict_clothing_type(saved_path, model=type_clf)
                    pred_type = pred["predicted_type"]
                    pred_conf = pred["confidence"]
                else:
                    pred_type = "top"
                    pred_conf = 0.0

                prep = preprocess_image(saved_path)
                feats = extract_item_features(saved_path, item_type=pred_type)
                st.session_state["staged_uploads"][file_key] = {
                    "path": str(saved_path),
                    "name": uf.name,
                    "pred_type": pred_type,
                    "pred_conf": pred_conf,
                    "masked_rgb": prep["masked_rgb"],
                    "features": feats,
                }
            except ValueError as err:
                _cleanup_orphan_file(str(saved_path))
                st.error(f"{uf.name}: {err}")

    for file_key, staged in list(st.session_state["staged_uploads"].items()):
        feats = staged["features"]
        tags = feats["tags"]
        with st.container(border=True):
            st.markdown(f"**Review & Confirm Upload:** `{staged['name']}`")
            col_img, col_cut, col_form = st.columns([1, 1, 2.2])
            with col_img:
                _render_image_safe(staged["path"], caption="Original photo")
            with col_cut:
                st.image(
                    staged["masked_rgb"],
                    caption=f"Background removed ({feats['preprocess_method']})",
                    width="stretch",
                )
                st.markdown(
                    _color_badge_html(tags["color"])
                    + f"<span class='pill pill-accent'>AI: {staged['pred_type']} ({staged['pred_conf'] * 100:.0f}%)</span>",
                    unsafe_allow_html=True,
                )

            with col_form:
                with st.form(key=f"confirm_{file_key}"):
                    c1, c2, c3 = st.columns(3)
                    sel_type = c1.selectbox(
                        "Type",
                        CLOTHING_TYPES,
                        index=CLOTHING_TYPES.index(tags["type"]),
                    )
                    color_choices = (
                        STANDARD_COLORS
                        if tags["color"] in STANDARD_COLORS
                        else [tags["color"], *STANDARD_COLORS]
                    )
                    sel_color = c2.selectbox(
                        "Dominant Color",
                        color_choices,
                        index=color_choices.index(tags["color"]),
                    )
                    sel_pattern = c3.selectbox(
                        "Pattern",
                        ["plain", "patterned"],
                        index=0 if tags["pattern"] == "plain" else 1,
                    )

                    c4, c5, c6 = st.columns(3)
                    sel_season = c4.selectbox(
                        "Season",
                        SEASONS,
                        index=SEASONS.index(tags["season"]) if tags["season"] in SEASONS else 0,
                    )
                    sel_occasion = c5.selectbox(
                        "Occasion",
                        OCCASIONS,
                        index=OCCASIONS.index(tags["occasion"]) if tags["occasion"] in OCCASIONS else 0,
                    )
                    fabric_choices = (
                        FABRICS if tags["fabric"] in FABRICS else [tags["fabric"], *FABRICS]
                    )
                    sel_fabric = c6.selectbox(
                        "Fabric (choose 'sandal' for open shoes)",
                        fabric_choices,
                        index=fabric_choices.index(tags["fabric"]),
                    )

                    btn_save, btn_discard = st.columns(2)
                    saved_clicked = btn_save.form_submit_button(
                        "Confirm & Save to Wardrobe", type="primary"
                    )
                    discard_clicked = btn_discard.form_submit_button("Discard")

                    if saved_clicked:
                        color_info = dict(feats["color_info"])
                        color_info["color_name"] = sel_color
                        color_info["is_neutral"] = sel_color in NEUTRAL_COLORS
                        tex_info = dict(feats["texture_info"])
                        tex_info["pattern"] = sel_pattern
                        updated_vec = build_feature_vector(
                            color_info,
                            tex_info,
                            item_type=sel_type,
                            season=sel_season,
                            occasion=sel_occasion,
                        )
                        item_id = db.add_clothing_item(
                            image_path=staged["path"],
                            item_type=sel_type,
                            color=sel_color,
                            season=sel_season,
                            occasion=sel_occasion,
                            fabric=sel_fabric,
                            pattern=sel_pattern,
                            is_neutral=color_info["is_neutral"],
                            feature_vector=updated_vec,
                        )
                        st.session_state["saved_upload_keys"].add(file_key)
                        del st.session_state["staged_uploads"][file_key]
                        st.session_state["uploader_counter"] += 1
                        st.success(f"Saved item #{item_id} ({sel_color} {sel_type}) to your wardrobe!")
                        st.rerun()

                    if discard_clicked:
                        _cleanup_orphan_file(staged["path"])
                        st.session_state["saved_upload_keys"].add(file_key)
                        del st.session_state["staged_uploads"][file_key]
                        st.session_state["uploader_counter"] += 1
                        st.info(f"Discarded '{staged['name']}'.")
                        st.rerun()

    st.divider()
    st.subheader("Your Digital Closet")
    items = db.get_wardrobe_items()
    if not items:
        st.info("Your closet is empty. Upload at least 1 top and 1 bottom above to unlock outfit recommendations.")
        return

    f1, f2, f3 = st.columns([1, 1, 1.5])
    filter_type = f1.selectbox("Filter by Type", ["All", *CLOTHING_TYPES])
    filter_occ = f2.selectbox("Filter by Occasion", ["All", *OCCASIONS])
    search_q = f3.text_input("Search color or fabric", placeholder="e.g., navy, denim, leather")

    filtered = items
    if filter_type != "All":
        filtered = [it for it in filtered if it["type"] == filter_type]
    if filter_occ != "All":
        filtered = [it for it in filtered if it["occasion"] == filter_occ]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = [
            it
            for it in filtered
            if q in it["color"].lower() or q in it["fabric"].lower() or q in it["season"].lower()
        ]

    st.caption(f"Showing {len(filtered)} of {len(items)} items")
    cols = st.columns(4)
    for idx, item in enumerate(filtered):
        with cols[idx % 4]:
            with st.container(border=True):
                alt_text = f"{item['color']} {item['pattern']} {item['type']} ({item['occasion']})"
                _render_image_safe(item["image_path"], caption=alt_text)
                st.markdown(f"**#{item['item_id']} · {item['type'].title()}**")
                st.markdown(
                    _color_badge_html(item["color"])
                    + f"<span class='pill'>{item['pattern']}</span>"
                    + f"<span class='pill pill-accent'>{item['occasion']}</span>"
                    + f"<span class='pill'>{item['season']}</span>"
                    + f"<span class='pill'>{item['fabric']}</span>",
                    unsafe_allow_html=True,
                )
                if st.button("Delete item", key=f"del_{item['item_id']}"):
                    db.delete_clothing_item(item["item_id"])
                    _cleanup_orphan_file(item["image_path"])
                    st.warning(f"Deleted item #{item['item_id']}.")
                    st.rerun()


def page_get_outfit(match_clf) -> None:
    """Page 2: Pick city/weather and event, run PuLP optimizer, and keep lookbook cards interactive."""
    st.subheader("2. Today's Styling Brief")
    items = db.get_wardrobe_items()

    if not items:
        st.warning("Your wardrobe is empty! Go to **1. Upload Wardrobe** and add clothes first.")
        return

    api_key = _active_openweather_key()

    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            default_city = get_secret("DEFAULT_CITY", "Mathura")
            city = st.text_input(
                "City (Live Weather)",
                value=default_city,
                placeholder="e.g. Mathura, Mumbai, Delhi, Shimla",
                help="Enter any city name to fetch live temperature, humidity, wind, and rain status automatically.",
            )
            manual_override = st.checkbox("Override weather manually (test rain / cold / heat)")
            manual_temp = None
            manual_cond = None
            live_weather = None
            if manual_override:
                manual_temp = st.slider(
                    "Temperature (C)", min_value=-5.0, max_value=45.0, value=14.0, step=0.5
                )
                manual_cond = st.selectbox(
                    "Condition", ["clear", "clouds", "rain", "thunderstorm", "cold"]
                )
            else:
                if st.button("Refresh Live Weather"):
                    _get_live_weather_cached.clear()
                clean_city = city.strip() or default_city
                live_weather = _get_live_weather_cached(clean_city, api_key)

        with col2:
            default_event_idx = 0
            if "calendar_event" in st.session_state and st.session_state["calendar_event"] in EVENTS:
                default_event_idx = EVENTS.index(st.session_state["calendar_event"])
            event = st.selectbox("Today's Event / Occasion", EVENTS, index=default_event_idx)

            if st.button("Check Google Calendar (Optional)"):
                cal = fetch_today_calendar_event()
                if cal["available"] and cal["mapped_event"]:
                    st.session_state["calendar_event"] = cal["mapped_event"]
                    st.success(f"{cal['message']} -> mapped to '{cal['mapped_event']}'")
                    st.rerun()
                else:
                    st.info(cal["message"])

        if live_weather and not manual_override:
            _render_weather_card(live_weather)

        if st.button("Recommend Top 3 Outfits", type="primary", width="stretch"):
            if manual_override:
                weather = get_weather(
                    city,
                    manual_temp_c=manual_temp,
                    manual_condition=manual_cond,
                    api_key=api_key if api_key else None,
                )
            else:
                clean_city = city.strip() or default_city
                weather = _get_live_weather_cached(clean_city, api_key)
            st.session_state["last_weather"] = weather
            st.session_state["last_event"] = event

            history = db.get_outfit_history()
            ratings = db.get_ratings_with_outfits()
            pair_scorer = (
                build_cached_pair_scorer(items, model=match_clf)
                if match_clf is not None
                else default_pair_compatibility
            )

            result = recommend_outfits(
                items=items,
                weather=weather,
                event=event,
                outfit_history=history,
                rated_outfits=ratings,
                pair_match_fn=pair_scorer,
            )
            db.get_logger().info(
                "RECOMMEND city=%s temp=%s rainy=%s event=%s count=%s elapsed=%.3fs",
                weather.get("city"),
                weather.get("temp_c"),
                weather.get("is_rainy"),
                event,
                len(result["outfits"]),
                result["elapsed_seconds"],
            )
            st.session_state["last_recommendation"] = result
            st.session_state["worn_outfit_map"] = {}

    stored = st.session_state.get("last_recommendation")
    if stored:
        if stored.get("error"):
            st.error(stored["error"])
        else:
            st.success(
                f"Styled {len(stored['outfits'])} diverse outfits in {stored['elapsed_seconds']:.2f}s."
            )
            page_results(embedded=True, show_weather=bool(manual_override))


def page_results(embedded: bool = False, show_weather: bool = True) -> None:
    """Page 3: Display Top 3 diverse lookbook cards with suitability score, reason, wear & rate."""
    if not embedded:
        st.subheader("3. Lookbook — Top 3 Recommended Outfits")

    result = st.session_state.get("last_recommendation")
    weather = st.session_state.get("last_weather")
    event = st.session_state.get("last_event", "casual")

    if not result or not result.get("outfits"):
        st.info("No recommendations generated yet. Go to **2. Get Outfit** and click **Recommend Top 3 Outfits**.")
        return

    if weather and show_weather:
        _render_weather_card(weather, event=event)

    for warn in result.get("warnings", []):
        st.warning(warn)

    worn_map = st.session_state.setdefault("worn_outfit_map", {})

    for outfit in result["outfits"]:
        rank = outfit["rank"]
        suit = outfit.get("suitability_score", int(round(outfit.get("score", 0.5) * 100)))
        badge = "Best Match" if rank == 1 else f"Alternative #{rank}"
        with st.container(border=True):
            h_col1, h_col2 = st.columns([3, 1])
            h_col1.markdown(
                f"### Outfit #{rank} <span class='pill pill-accent'>{badge} · Suitability score: {suit}%</span>",
                unsafe_allow_html=True,
            )
            h_col1.progress(min(1.0, max(0.0, suit / 100.0)))

            if h_col2.button("Mark as Worn Today", key=f"wear_{rank}_{embedded}", type="primary" if rank == 1 else "secondary"):
                outfit_id = db.log_worn_outfit(
                    item_ids=outfit["item_ids"],
                    score=outfit["score"],
                    event=event,
                )
                worn_map[rank] = outfit_id
                st.session_state["last_worn_outfit_id"] = outfit_id
                st.success(
                    f"Logged Outfit #{outfit_id} as worn today! "
                    "It will receive a 7-day repeat penalty next time."
                )

            st.markdown(
                f"<div class='reason-box'><strong>Why this works:</strong> {outfit['reason']}</div>",
                unsafe_allow_html=True,
            )

            item_cols = st.columns(len(outfit["items"]))
            for idx, item in enumerate(outfit["items"]):
                with item_cols[idx]:
                    caption = f"{item['type'].title()} (#{item['item_id']})"
                    _render_image_safe(item["image_path"], caption=caption)
                    st.markdown(
                        _color_badge_html(item["color"])
                        + f"<span class='pill'>{item['pattern']}</span>"
                        + f"<span class='pill'>{item['fabric']}</span>",
                        unsafe_allow_html=True,
                    )

            if rank in worn_map:
                st.divider()
                r_col1, r_col2 = st.columns([2, 1])
                stars = r_col1.slider(
                    f"Rate Outfit #{rank}",
                    min_value=1,
                    max_value=5,
                    value=5,
                    key=f"rate_slider_{rank}_{embedded}",
                )
                if r_col2.button("Save Rating", key=f"rate_btn_{rank}_{embedded}"):
                    db.add_outfit_rating(worn_map[rank], stars)
                    st.success(f"Saved {stars}/5 rating for Outfit #{worn_map[rank]}!")


def page_rate_and_history() -> None:
    """Page 4: Rate worn outfits (1-5 stars) and browse wear timeline with item previews."""
    st.subheader("4. Wear Log & Outfit Ratings")
    history = db.get_outfit_history()
    items_by_id = {it["item_id"]: it for it in db.get_wardrobe_items()}

    if not history:
        st.info("No outfits have been marked as worn yet. Recommend and mark an outfit on **2. Get Outfit** first.")
        return

    with st.container(border=True):
        outfit_options = {
            f"Outfit #{h['outfit_id']} · {h['date']} · {h['event'].title()} (items {h['item_ids']})": h["outfit_id"]
            for h in history
        }
        selected_label = st.selectbox("Select a worn outfit to rate", list(outfit_options.keys()))
        stars = st.slider("Your Rating (Stars)", min_value=1, max_value=5, value=5)

        if st.button("Save Star Rating", type="primary"):
            oid = outfit_options[selected_label]
            db.add_outfit_rating(oid, stars)
            st.success(f"Saved {stars}/5 star rating for Outfit #{oid}. Future recommendations will boost these pieces!")
            st.rerun()

    st.divider()
    st.subheader("Recent Wear Timeline (7-Day Repeat Window)")
    for entry in history[:10]:
        stars_str = f"{'★' * int(entry['stars'])}{'☆' * (5 - int(entry['stars']))}" if entry.get("stars") else "Not rated yet"
        with st.container(border=True):
            st.markdown(
                f"**Outfit #{entry['outfit_id']}** · `{entry['date']}` · "
                f"<span class='pill pill-accent'>{entry['event'].title()}</span> · "
                f"Suitability: `{int(round(entry['score'] * 100))}%` · Rating: **{stars_str}**",
                unsafe_allow_html=True,
            )
            matched_items = [items_by_id[iid] for iid in entry["item_ids"] if iid in items_by_id]
            if matched_items:
                tcols = st.columns(min(4, len(matched_items)))
                for idx, it in enumerate(matched_items):
                    with tcols[idx % 4]:
                        _render_image_safe(
                            it["image_path"],
                            caption=f"{it['color']} {it['type']}",
                            width=110,
                        )


def main() -> None:
    """Entry point for the 4-page ClosetIQ Streamlit application."""
    ensure_directories()
    db.init_db()
    _inject_custom_css()
    type_clf, match_clf = _load_models()

    items = db.get_wardrobe_items()
    history = db.get_outfit_history()

    st.sidebar.markdown("## 👔 ClosetIQ")
    st.sidebar.caption("Personalized Wardrobe Stylist")
    page = st.sidebar.radio(
        "Navigate",
        [
            "1. Upload Wardrobe",
            "2. Get Outfit",
            "3. Results",
            "4. Rate & Mark as Worn",
        ],
    )

    if type_clf is None or match_clf is None:
        st.sidebar.warning("One or more trained models are missing. Run `python train_all.py`.")

    _render_top_header(items, history)

    if page == "1. Upload Wardrobe":
        page_upload_wardrobe(type_clf)
    elif page == "2. Get Outfit":
        page_get_outfit(match_clf)
    elif page == "3. Results":
        page_results(embedded=False)
    else:
        page_rate_and_history()


if __name__ == "__main__":
    main()
