"""
Optional Open-Meteo Local Weather & Spray-Window Guard for AgriScan.

Queries Open-Meteo's `/v1/forecast` hourly forecast for precipitation probability,
10m wind speed, and relative humidity, failing gracefully on timeout or network error
so `/predict` never blocks or fails when offline.
"""

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, List, Optional

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


@dataclass(frozen=True)
class WeatherAdvisoryResult:
    """Structured local spray-window & humidity risk output from Open-Meteo."""

    available: bool
    spray_safe: Optional[bool]
    spray_advice: str
    fungal_risk_alert: bool
    max_precip_prob_24h: Optional[float] = None
    max_wind_kmh_24h: Optional[float] = None
    max_humidity_48h: Optional[float] = None
    blight_conducive_48h: bool = False
    blight_risk_hours_48h: int = 0
    min_temp_c_48h: Optional[float] = None
    max_temp_c_48h: Optional[float] = None
    source: str = "open-meteo"
    note: Optional[str] = None


def _numeric_window(values: Any, limit: int) -> List[float]:
    if not isinstance(values, list):
        return []
    out: List[float] = []
    for item in values[:limit]:
        if item is None:
            continue
        try:
            num = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num):
            out.append(num)
    return out


def check_spray_weather(
    lat: float,
    lon: float,
    condition: Optional[str] = None,
    timeout_sec: float = 2.5,
) -> WeatherAdvisoryResult:
    """
    Fetches 48-hour hourly forecast from Open-Meteo and evaluates next-24h spray safety
    and 48h high-humidity fungal risk. Fails gracefully with `available=False`.
    """
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return WeatherAdvisoryResult(
            available=False,
            spray_safe=None,
            spray_advice="Invalid coordinates; local weather check skipped.",
            fungal_risk_alert=False,
            source="open-meteo",
            note="Coordinates must be numeric latitude/longitude values.",
        )

    if not (math.isfinite(lat_f) and math.isfinite(lon_f) and -90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return WeatherAdvisoryResult(
            available=False,
            spray_safe=None,
            spray_advice="Coordinates out of range; local weather check skipped.",
            fungal_risk_alert=False,
            source="open-meteo",
            note="Latitude must be within [-90, 90] and longitude within [-180, 180].",
        )

    params = urllib.parse.urlencode({
        "latitude": f"{lat_f:.6f}",
        "longitude": f"{lon_f:.6f}",
        "hourly": "precipitation_probability,wind_speed_10m,relative_humidity_2m,temperature_2m",
        "forecast_days": 2,
        "timezone": "auto",
    })
    url = f"{OPEN_METEO_FORECAST_URL}?{params}"

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AgriScan/1.0 (+local-weather-spray-guard)"},
        )
        with urllib.request.urlopen(req, timeout=max(0.1, float(timeout_sec))) as resp:
            raw = resp.read().decode("utf-8")
        payload = json.loads(raw)
    except Exception as exc:
        return WeatherAdvisoryResult(
            available=False,
            spray_safe=None,
            spray_advice=(
                "Local weather check unavailable; confirm calm wind and dry weather on site before spraying."
            ),
            fungal_risk_alert=False,
            source="open-meteo",
            note=f"Weather lookup failed gracefully: {exc}",
        )

    hourly = payload.get("hourly") if isinstance(payload, dict) else None
    if not isinstance(hourly, dict):
        return WeatherAdvisoryResult(
            available=False,
            spray_safe=None,
            spray_advice=(
                "Local weather forecast format incomplete; inspect local wind and rain before spraying."
            ),
            fungal_risk_alert=False,
            source="open-meteo",
            note="Missing 'hourly' block in Open-Meteo response.",
        )

    precip_24h = _numeric_window(hourly.get("precipitation_probability"), 24)
    wind_24h = _numeric_window(hourly.get("wind_speed_10m"), 24)
    humidity_48h = _numeric_window(hourly.get("relative_humidity_2m"), 48)
    temp_48h = _numeric_window(hourly.get("temperature_2m"), 48)

    if not precip_24h and not wind_24h and not humidity_48h and not temp_48h:
        return WeatherAdvisoryResult(
            available=False,
            spray_safe=None,
            spray_advice="No hourly forecast data returned; check local weather before spraying.",
            fungal_risk_alert=False,
            source="open-meteo",
            note="Empty hourly arrays in Open-Meteo response.",
        )

    max_precip = round(max(precip_24h), 1) if precip_24h else None
    max_wind = round(max(wind_24h), 1) if wind_24h else None
    max_humidity = round(max(humidity_48h), 1) if humidity_48h else None
    min_temp_48h = round(min(temp_48h), 1) if temp_48h else None
    max_temp_48h = round(max(temp_48h), 1) if temp_48h else None

    blight_risk_hours_48h = sum(
        1
        for rh, temp_c in zip(humidity_48h, temp_48h)
        if rh >= 80.0 and 10.0 <= temp_c <= 28.0
    )
    blight_conducive_48h = blight_risk_hours_48h >= 3

    rain_block = max_precip is not None and max_precip >= 50.0
    wind_block = max_wind is not None and max_wind >= 20.0
    spray_safe = not (rain_block or wind_block)
    fungal_risk_alert = bool((max_humidity is not None and max_humidity >= 80.0) or blight_conducive_48h)

    reasons: List[str] = []
    if rain_block:
        reasons.append(f"high rain probability ({max_precip:.0f}% >= 50%)")
    if wind_block:
        reasons.append(f"strong wind ({max_wind:.1f} km/h >= 20 km/h)")

    if spray_safe:
        advice = (
            "Next-24h forecast looks favorable for spraying "
            f"(max rain prob {max_precip if max_precip is not None else 'N/A'}%, "
            f"max wind {max_wind if max_wind is not None else 'N/A'} km/h); "
            "spray during calm early morning or late afternoon hours."
        )
    else:
        advice = (
            "Hold foliar spraying for the next 24 hours due to "
            + " and ".join(reasons)
            + " to avoid wash-off and spray drift."
        )

    if fungal_risk_alert:
        cond_prefix = f"for {condition} " if condition and condition.lower() != "healthy" else ""
        if blight_conducive_48h:
            advice += (
                f" 48h blight-conducive temp+humidity window ({blight_risk_hours_48h}h at "
                f"10-28 C & >=80% RH, peak {max_humidity:.0f}%) elevates fungal/oomycete "
                f"spread risk {cond_prefix}—prioritize canopy airflow and scouting."
            )
        else:
            advice += (
                f" High 48h humidity alert ({max_humidity:.0f}% >= 80%) elevates fungal/oomycete "
                f"spread risk {cond_prefix}—prioritize canopy airflow and scouting."
            )

    return WeatherAdvisoryResult(
        available=True,
        spray_safe=spray_safe,
        spray_advice=advice,
        fungal_risk_alert=fungal_risk_alert,
        max_precip_prob_24h=max_precip,
        max_wind_kmh_24h=max_wind,
        max_humidity_48h=max_humidity,
        blight_conducive_48h=blight_conducive_48h,
        blight_risk_hours_48h=blight_risk_hours_48h,
        min_temp_c_48h=min_temp_48h,
        max_temp_c_48h=max_temp_48h,
        source="open-meteo",
        note=None,
    )
