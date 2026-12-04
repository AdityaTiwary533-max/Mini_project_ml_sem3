"""Live city weather client (OpenWeather or keyless Open-Meteo) with cache fallback."""

import json
import os
from datetime import datetime
from pathlib import Path

import requests

from config.settings import PROJECT_ROOT, WEATHER_CACHE_PATH, get_secret
from src.db import get_logger

OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
RAIN_KEYWORDS = ("rain", "drizzle", "thunderstorm", "shower", "storm")

WMO_WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast clouds",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm",
}


def wmo_code_to_condition(code: int | float | None) -> str:
    """Translate an Open-Meteo WMO weather code into a readable condition label."""
    if code is None:
        return "clear"
    try:
        return WMO_WEATHER_DESCRIPTIONS.get(int(code), "partly cloudy")
    except (TypeError, ValueError):
        return "clear"


def _is_rainy_text(text: str) -> bool:
    """Return True when weather description indicates wet/rainy conditions."""
    lowered = text.lower()
    return any(word in lowered for word in RAIN_KEYWORDS)


def _city_key(city: str) -> str:
    return (city or "").strip().lower() or "default city"


def _load_cached_weather(city: str, cache_path: Path) -> dict | None:
    """Read last saved weather snapshot for the requested city if available."""
    if not cache_path.exists():
        return None
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None

    key = _city_key(city)
    if isinstance(data, dict) and "by_city" in data:
        entry = data["by_city"].get(key)
        if isinstance(entry, dict) and "temp_c" in entry and "condition" in entry:
            return dict(entry)
        return None

    if isinstance(data, dict) and _city_key(data.get("city", "")) == key:
        if "temp_c" in data and "condition" in data:
            return dict(data)
    return None


def _save_weather_cache(weather: dict, cache_path: Path, query_city: str) -> None:
    """Persist successful API weather response keyed by normalized city name."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    store: dict = {"by_city": {}}
    if cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if isinstance(existing, dict) and isinstance(existing.get("by_city"), dict):
                store = existing
        except (OSError, json.JSONDecodeError):
            store = {"by_city": {}}

    store["by_city"][_city_key(query_city)] = weather
    store["by_city"][_city_key(weather.get("city", query_city))] = weather

    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(store, handle, indent=2)


def save_openweather_key_local(api_key: str, default_city: str = "Mathura") -> Path:
    """Save an OpenWeather API key into local git-ignored .env and update process env."""
    clean_key = (api_key or "").strip()
    clean_city = (default_city or "Mathura").strip() or "Mathura"
    env_path = PROJECT_ROOT / ".env"

    lines = []
    found_key = False
    found_city = False
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            if raw_line.startswith("OPENWEATHER_API_KEY="):
                lines.append(f"OPENWEATHER_API_KEY={clean_key}")
                found_key = True
            elif raw_line.startswith("DEFAULT_CITY="):
                lines.append(f"DEFAULT_CITY={clean_city}")
                found_city = True
            else:
                lines.append(raw_line)

    if not found_key:
        lines.append(f"OPENWEATHER_API_KEY={clean_key}")
    if not found_city:
        lines.append(f"DEFAULT_CITY={clean_city}")

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ["OPENWEATHER_API_KEY"] = clean_key
    os.environ["DEFAULT_CITY"] = clean_city
    return env_path


def test_openweather_connection(city: str, api_key: str) -> dict:
    """Test an OpenWeather API key directly without falling back silently."""
    clean_city = (city or "").strip() or "Mathura"
    clean_key = (api_key or "").strip()
    if not clean_key:
        return {"ok": False, "error": "Please enter an OpenWeather API key first."}

    try:
        resp = requests.get(
            OPENWEATHER_URL,
            params={"q": clean_city, "appid": clean_key, "units": "metric"},
            timeout=6,
        )
        if resp.status_code == 401:
            return {
                "ok": False,
                "error": (
                    "HTTP 401 (Invalid or unactivated API key). "
                    "Note: brand-new OpenWeather keys take 10–15 minutes to activate."
                ),
            }
        if resp.status_code != 200:
            return {"ok": False, "error": f"OpenWeather HTTP {resp.status_code}: {resp.text[:140]}"}

        payload = resp.json()
        main = payload.get("main", {})
        weather_info = (payload.get("weather") or [{}])[0]
        cond = str(weather_info.get("description") or weather_info.get("main") or "clear").lower()
        wind_ms = float((payload.get("wind") or {}).get("speed", 0.0))
        return {
            "ok": True,
            "city": payload.get("name") or clean_city,
            "temp_c": round(float(main.get("temp", 22.0)), 1),
            "feels_like_c": round(float(main.get("feels_like", main.get("temp", 22.0))), 1),
            "humidity": int(main.get("humidity", 50)),
            "wind_kmh": round(wind_ms * 3.6, 1),
            "condition": cond,
            "is_rainy": _is_rainy_text(cond),
        }
    except Exception as exc:
        get_logger().error("WEATHER_TEST_ERROR city=%s err=%s", clean_city, exc)
        return {"ok": False, "error": f"Connection failed: {exc}"}


def _fetch_openweather_weather(city: str, api_key: str) -> dict:
    """Fetch live weather from OpenWeatherMap using an explicit API key."""
    resp = requests.get(
        OPENWEATHER_URL,
        params={"q": city, "appid": api_key, "units": "metric"},
        timeout=6,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenWeather HTTP {resp.status_code}: {resp.text[:120]}")

    payload = resp.json()
    main = payload["main"]
    temp_c = float(main["temp"])
    feels_c = float(main.get("feels_like", temp_c))
    humidity = int(main.get("humidity", 50))
    wind_kmh = round(float((payload.get("wind") or {}).get("speed", 0.0)) * 3.6, 1)
    weather_info = (payload.get("weather") or [{}])[0]
    cond = str(weather_info.get("description") or weather_info.get("main") or "clear").lower()
    return {
        "city": payload.get("name") or city,
        "temp_c": round(temp_c, 1),
        "feels_like_c": round(feels_c, 1),
        "humidity": humidity,
        "wind_kmh": wind_kmh,
        "condition": cond,
        "is_rainy": _is_rainy_text(cond),
        "source": "openweather",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }


def _fetch_open_meteo_weather(city: str) -> dict:
    """Fetch live weather for any city via Open-Meteo (free, no API key needed)."""
    geo_resp = requests.get(
        OPEN_METEO_GEOCODE_URL,
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=6,
    )
    if geo_resp.status_code != 200:
        raise RuntimeError(f"Open-Meteo Geocoding HTTP {geo_resp.status_code}")

    geo_data = geo_resp.json()
    results = geo_data.get("results") or []
    if not results:
        raise ValueError(f"City '{city}' could not be found.")

    place = results[0]
    resolved_city = place.get("name") or city
    country = place.get("country") or place.get("country_code") or ""
    display_city = f"{resolved_city}, {country}" if country else resolved_city

    forecast_resp = requests.get(
        OPEN_METEO_FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        },
        timeout=6,
    )
    if forecast_resp.status_code != 200:
        raise RuntimeError(f"Open-Meteo Forecast HTTP {forecast_resp.status_code}")

    current = forecast_resp.json().get("current") or {}
    if "temperature_2m" not in current:
        raise RuntimeError("Open-Meteo returned incomplete weather payload.")

    temp_c = float(current["temperature_2m"])
    feels_c = float(current.get("apparent_temperature", temp_c))
    humidity_raw = current.get("relative_humidity_2m")
    wind_raw = current.get("wind_speed_10m")
    cond = wmo_code_to_condition(current.get("weather_code"))

    return {
        "city": display_city,
        "temp_c": round(temp_c, 1),
        "feels_like_c": round(feels_c, 1),
        "humidity": int(humidity_raw) if humidity_raw is not None else None,
        "wind_kmh": round(float(wind_raw), 1) if wind_raw is not None else None,
        "condition": cond,
        "is_rainy": _is_rainy_text(cond),
        "source": "open-meteo",
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }


def get_weather(
    city: str,
    manual_temp_c: float | None = None,
    manual_condition: str | None = None,
    api_key: str | None = None,
    cache_path: Path = WEATHER_CACHE_PATH,
    allow_live_fallback: bool = True,
) -> dict:
    """Fetch live city weather (OpenWeather or keyless Open-Meteo), else cache/default."""
    clean_city = (city or "").strip() or "Default City"

    if manual_temp_c is not None:
        cond = (manual_condition or "clear").strip().lower()
        return {
            "city": clean_city,
            "temp_c": float(manual_temp_c),
            "feels_like_c": float(manual_temp_c),
            "humidity": None,
            "wind_kmh": None,
            "condition": cond,
            "is_rainy": _is_rainy_text(cond),
            "source": "manual",
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
        }

    key = api_key if api_key is not None else get_secret("OPENWEATHER_API_KEY")
    has_key = bool(key and key != "your_openweather_api_key_here")
    last_error = ""

    if has_key:
        try:
            result = _fetch_openweather_weather(clean_city, key)
            _save_weather_cache(result, cache_path, clean_city)
            return result
        except Exception as exc:
            last_error = str(exc)
            get_logger().warning("OPENWEATHER_ERROR city=%s err=%s", clean_city, exc)

    if allow_live_fallback:
        try:
            result = _fetch_open_meteo_weather(clean_city)
            _save_weather_cache(result, cache_path, clean_city)
            return result
        except Exception as exc:
            last_error = str(exc)
            get_logger().error("LIVE_WEATHER_ERROR city=%s err=%s", clean_city, exc)

    cached = _load_cached_weather(clean_city, cache_path)
    if cached:
        cached["source"] = "cache_fallback"
        cached["warning"] = (
            f"Live weather unavailable ({last_error or 'offline'}); "
            f"showing last cached weather for {clean_city} ({cached['temp_c']} C, {cached['condition']})."
        )
        return cached

    return {
        "city": clean_city,
        "temp_c": 22.0,
        "feels_like_c": 22.0,
        "humidity": None,
        "wind_kmh": None,
        "condition": "clear",
        "is_rainy": False,
        "source": "default_fallback",
        "warning": (
            f"Live weather unavailable ({last_error or 'offline mode'}); "
            f"using default weather (22.0 C, clear) for {clean_city}."
        ),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }
