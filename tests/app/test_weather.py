"""
Offline unit tests for the Open-Meteo spray-window guard (app/weather.py).
"""

import json
import urllib.error
import urllib.request

from app.weather import WeatherAdvisoryResult, check_spray_weather


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_weather_safe_spray_window(monkeypatch):
    payload = {
        "hourly": {
            "precipitation_probability": [10] * 24 + [75] * 24,
            "wind_speed_10m": [8.5] * 24 + [25.0] * 24,
            "relative_humidity_2m": [65] * 48,
        }
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=2.5: _FakeHTTPResponse(payload))

    res = check_spray_weather(lat=17.385, lon=78.4867, condition="Early blight")
    assert isinstance(res, WeatherAdvisoryResult)
    assert res.available is True
    assert res.spray_safe is True
    assert res.fungal_risk_alert is False
    assert res.max_precip_prob_24h == 10.0
    assert res.max_wind_kmh_24h == 8.5
    assert res.max_humidity_48h == 65.0
    assert res.source == "open-meteo"
    assert "favorable" in res.spray_advice.lower()


def test_weather_blocks_rain_and_wind_and_flags_high_humidity(monkeypatch):
    # Rain >= 50% in first 24h
    rain_payload = {
        "hourly": {
            "precipitation_probability": [20] * 10 + [65] + [10] * 37,
            "wind_speed_10m": [9.0] * 48,
            "relative_humidity_2m": [70] * 30 + [88] * 18,  # Peak in 48h window >= 80
        }
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=2.5: _FakeHTTPResponse(rain_payload))
    res_rain = check_spray_weather(lat=17.385, lon=78.4867, condition="Late blight")
    assert res_rain.available is True
    assert res_rain.spray_safe is False
    assert res_rain.fungal_risk_alert is True
    assert "rain" in res_rain.spray_advice.lower()
    assert "humidity" in res_rain.spray_advice.lower()

    # Wind >= 20 km/h in first 24h
    wind_payload = {
        "hourly": {
            "precipitation_probability": [10] * 48,
            "wind_speed_10m": [22.4] + [10.0] * 47,
            "relative_humidity_2m": [60] * 48,
        }
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=2.5: _FakeHTTPResponse(wind_payload))
    res_wind = check_spray_weather(lat=17.385, lon=78.4867)
    assert res_wind.available is True
    assert res_wind.spray_safe is False
    assert res_wind.fungal_risk_alert is False
    assert "wind" in res_wind.spray_advice.lower()


def test_weather_fails_gracefully_on_timeout_and_bad_coords(monkeypatch):
    def _raise_timeout(req, timeout=2.5):
        raise urllib.error.URLError(TimeoutError("timed out"))

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)
    res_timeout = check_spray_weather(lat=17.385, lon=78.4867, timeout_sec=0.5)
    assert res_timeout.available is False
    assert res_timeout.spray_safe is None
    assert res_timeout.source == "open-meteo"
    assert res_timeout.note and "timed out" in res_timeout.note.lower()

    res_bad_coords = check_spray_weather(lat=120.0, lon=78.0)
    assert res_bad_coords.available is False
    assert res_bad_coords.spray_safe is None


def test_weather_48h_temp_humidity_blight_conducive_window(monkeypatch):
    """Requests temperature_2m and flags 48h blight-conducive temp+humidity windows."""
    captured_urls = []
    payload = {
        "hourly": {
            "precipitation_probability": [10] * 48,
            "wind_speed_10m": [6.0] * 48,
            "relative_humidity_2m": [86] * 6 + [62] * 42,
            "temperature_2m": [18.5] * 6 + [29.5] * 42,
        }
    }

    def _fake_open(req, timeout=2.5):
        captured_urls.append(req.full_url)
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_open)
    res = check_spray_weather(lat=17.385, lon=78.4867, condition="Late blight")
    assert captured_urls and "temperature_2m" in captured_urls[0]
    assert res.available is True
    assert res.spray_safe is True
    assert res.blight_conducive_48h is True
    assert res.blight_risk_hours_48h == 6
    assert res.min_temp_c_48h == 18.5
    assert res.max_temp_c_48h == 29.5
    assert res.fungal_risk_alert is True
    assert "blight-conducive" in res.spray_advice.lower()

    # Hot-and-humid (>28 C) does not trigger moderate-temp blight window
    hot_payload = {
        "hourly": {
            "precipitation_probability": [10] * 48,
            "wind_speed_10m": [6.0] * 48,
            "relative_humidity_2m": [84] * 10 + [60] * 38,
            "temperature_2m": [33.0] * 48,
        }
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=2.5: _FakeHTTPResponse(hot_payload))
    hot_res = check_spray_weather(lat=17.385, lon=78.4867, condition="Late blight")
    assert hot_res.blight_conducive_48h is False
    assert hot_res.blight_risk_hours_48h == 0
    assert hot_res.fungal_risk_alert is True
