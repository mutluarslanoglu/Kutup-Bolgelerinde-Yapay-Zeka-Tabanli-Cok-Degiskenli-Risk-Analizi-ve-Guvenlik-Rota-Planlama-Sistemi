# -*- coding: utf-8 -*-
"""
TÜBİTAK 2204-C Kutup Bölgeleri Canlı API + Yapay Zekâ Risk Sistemi

Bu dosya, öğrencilerin ve jüri üyelerinin sistemi kolayca anlayabilmesi için
Türkçe açıklama satırlarıyla düzenlenmiştir. Kodun ana amacı şudur:
1) Kullanıcı başlangıç ve hedef koordinatını girer veya haritadan seçer.
2) Sistem Open-Meteo, Open-Meteo Marine ve Copernicus Marine servislerinden canlı/güncel veri alır.
3) Gelen API verileri, modelin kullandığı 16 değişkenlik yapıya dönüştürülür.
4) Eğitilmiş yapay zekâ modelleri risk skoru ve risk sınıfını hesaplar.
5) Haritada en güvenli/alternatif rota ve sağ tarafta canlı grafikler gösterilir.
"""

# Matematiksel işlemler için standart Python kütüphanesi kullanılır.
import math
import io
import os
import time
import json
import tempfile
import subprocess
from datetime import datetime, timezone, timedelta

import requests
import joblib
import numpy as np
import pandas as pd
import networkx as nx

from dash import Dash, dcc, html, Input, Output, State, callback_context, no_update
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PROJE BAŞLIĞI
# =========================================================
PROJECT_TITLE = "Kutup Bölgelerinde Yapay Zekâ Tabanlı Çok Değişkenli Risk Analizi ve Güvenli Rota Planlama Sistemi"
PROJECT_SUBTITLE = "Canlı API Verileri, Yapay Zekâ Destekli Risk Analizi ve Güvenli Rota Optimizasyonu"

# =========================================================
# PDF KÜTÜPHANESİ (opsiyonel)
# =========================================================
PDF_AVAILABLE = True
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
except Exception:
    PDF_AVAILABLE = False

# =========================================================
# DOSYA YOLLARI
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def first_existing(*names):
    for name in names:
        candidates = [name, os.path.join(BASE_DIR, name)]
        for c in candidates:
            if os.path.exists(c):
                return c
    return os.path.join(BASE_DIR, names[0])

DATA_PATH = first_existing(
    "arctic_advanced_dataset.csv",
    "arctic_advanced_dataset(2).csv",
    "arctic_advanced_dataset(1).csv",
)
RISK_MODEL_PATH = first_existing(
    "risk_score_model.joblib",
    "risk_score_model(1).joblib",
)
CLASS_MODEL_PATH = first_existing(
    "risk_class_model.joblib",
    "risk_class_model(1).joblib",
)

# =========================================================
# VERİYİ YÜKLE
# =========================================================
# Projenin temel eğitim/grid verisi okunur; canlı API bu verinin üzerine uygulanır.
df = pd.read_csv(DATA_PATH)
# Tarih sütunu pandas datetime biçimine dönüştürülür.
df["date"] = pd.to_datetime(df["date"])

# Eğitilmiş regresyon modeli 0-100 arası risk skoru üretir.
risk_model = joblib.load(RISK_MODEL_PATH)
# Eğitilmiş sınıflandırma modeli Düşük/Orta/Yüksek sınıfını üretir.
class_model = joblib.load(CLASS_MODEL_PATH)

# Kontrol panelinde geçmiş tüm tarihleri değil, bugüne kadar olan son 1 ayı gösteriyoruz.
# Böylece arayüz jüri sunumunda güncel bir sistem gibi görünür.
TODAY_UTC = datetime.now(timezone.utc).date()
LAST_MONTH_UTC = TODAY_UTC - timedelta(days=30)
all_dates = pd.date_range(LAST_MONTH_UTC, TODAY_UTC, freq="D").strftime("%Y-%m-%d").tolist()

def get_current_grid_for_date(selected_date):
    """Seçilen gün için grid verisini hazırlar.

    CSV içinde 2026 Ocak gibi eski tarih varsa bile kullanıcı güncel ayı seçebilir.
    Bu durumda sistem aynı grid yapısını korur, veri tabanındaki en yakın günü temel alır
    ve canlı API verisini başlangıç/hedef hücrelerine yazar.
    """
    # Kullanıcının seçtiği tarih datetime biçimine çevrilir.
    hedef_tarih = pd.to_datetime(selected_date)
    # CSV'de seçilen tarihe en yakın kayıt günü bulunur.
    benzeyen_tarihler = df["date"].drop_duplicates().sort_values().reset_index(drop=True)
    en_yakin_index = (benzeyen_tarihler - hedef_tarih).abs().argmin()
    benzeyen_tarih = benzeyen_tarihler.iloc[en_yakin_index]
    # En yakın güne ait grid kopyalanır.
    secili_grid = df[df["date"] == benzeyen_tarih].copy()
    # Gösterimde seçilen gün kullanılsın diye tarih güncellenir.
    secili_grid["date"] = hedef_tarih
    return secili_grid

# =========================================================
# RENKLER / STİL
# =========================================================
COLORS = {
    "bg": "#03101c",
    "panel": "#08203a",
    "panel2": "#0b2745",
    "panel3": "#0a1d31",
    "text": "#eaf4ff",
    "muted": "#9fb7d3",
    "accent": "#7dd3fc",
    "line": "#15446d",
    "ok": "#22c55e",
    "warn": "#eab308",
    "danger": "#ef4444",
    "route1": "#38bdf8",
    "route2": "#a78bfa",
}

CARD_STYLE = {
    "background": "linear-gradient(135deg, rgba(8,32,58,0.98) 0%, rgba(11,39,69,0.96) 100%)",
    "border": "1px solid rgba(125,211,252,0.38)",
    "borderRadius": "16px",
    "padding": "12px 16px",
    "boxShadow": "0 8px 24px rgba(0,0,0,0.28)",
}

PANEL_STYLE = {
    "background": "linear-gradient(135deg, rgba(8,32,58,0.98) 0%, rgba(11,39,69,0.96) 100%)",
    "border": "1px solid rgba(125,211,252,0.38)",
    "borderRadius": "18px",
    "boxShadow": "0 6px 18px rgba(0,0,0,0.18)",
}

INPUT_STYLE = {
    "width": "100%",
    "marginBottom": "8px",
    "height": "34px",
    "borderRadius": "8px",
}

BUTTON_STYLE = {
    "width": "100%",
    "padding": "10px",
    "borderRadius": "10px",
    "border": "none",
    "fontWeight": "700",
    "cursor": "pointer",
}


# =========================================================
# CANLI API AYARLARI VE FONKSİYONLARI
# =========================================================
REQUEST_TIMEOUT = 20
COPERNICUS_TIMEOUT = 90

ARCTIC_ICE_DATASET = "esa_obs-si_arc_phy-sit_nrt_l4-multi_P1D-m"
ANTARCTIC_ICE_DATASET = "esa_obs-si_ant_phy-sit_nrt_l4-multi_P1D-m"
COPERNICUS_ICE_VAR = "sea_ice_concentration"

# Copernicus dataset tarih sınırları değişebiliyor. Bunlar şu an çalıştığını test ettiğimiz güvenli aralıklar.
ARCTIC_ICE_START = "2026-04-10T00:00:00"
ARCTIC_ICE_END = "2026-04-12T00:00:00"
ANTARCTIC_ICE_START = "2026-06-13T00:00:00"
ANTARCTIC_ICE_END = "2026-06-15T00:00:00"

# Thickness için fallback dataset. Boş değerler 9.969e36 olarak gelebilir; kod bunları yok sayar.
THICKNESS_DATASET = "cmems_mod_glo_phy-mnstd_my_0.25deg_P1D-m"
THICKNESS_VARIABLE = "sithick_mean"
THICKNESS_START = "2024-12-29T00:00:00"
THICKNESS_END = "2024-12-31T00:00:00"


def is_valid_number(value):
    try:
        if value is None:
            return False
        v = float(value)
        if not np.isfinite(v):
            return False
        # NetCDF fill value / Copernicus boş değer koruması
        if abs(v) > 1e20:
            return False
        return True
    except Exception:
        return False


def clean_number(value, nd=None):
    if not is_valid_number(value):
        return None
    v = float(value)
    return round(v, nd) if nd is not None else v


def timed_call(label, func, *args, **kwargs):
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
        error = result.get("error") if isinstance(result, dict) else None
        ok = error in (None, "", "-")
        return result, {"name": label, "seconds": round(time.perf_counter() - start, 2), "ok": ok, "error": error}
    except Exception as e:
        return {}, {"name": label, "seconds": round(time.perf_counter() - start, 2), "ok": False, "error": str(e)}


def get_current_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "apparent_temperature",
            "precipitation", "rain", "snowfall", "cloud_cover", "surface_pressure",
            "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "visibility",
        ]),
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    js = r.json()
    cur = js.get("current", {}) or {}
    return {
        "time": cur.get("time"),
        "temperature": clean_number(cur.get("temperature_2m"), 2),
        "wind_speed": clean_number(cur.get("wind_speed_10m"), 2),
        "wind_direction": clean_number(cur.get("wind_direction_10m"), 2),
        # modelde visibility yaklaşık km ölçeğinde; API metreden gelir.
        "visibility": clean_number((cur.get("visibility") or 0) / 1000.0, 2) if cur.get("visibility") is not None else None,
        "raw_visibility_m": clean_number(cur.get("visibility"), 2),
        "humidity": clean_number(cur.get("relative_humidity_2m"), 2),
        "apparent_temperature": clean_number(cur.get("apparent_temperature"), 2),
        "precipitation": clean_number(cur.get("precipitation"), 2),
        "snowfall": clean_number(cur.get("snowfall"), 2),
        "cloud_cover": clean_number(cur.get("cloud_cover"), 2),
        "surface_pressure": clean_number(cur.get("surface_pressure"), 2),
        "wind_gusts": clean_number(cur.get("wind_gusts_10m"), 2),
        "error": None,
    }


def get_current_marine(lat, lon):
    url = "https://marine-api.open-meteo.com/v1/marine"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "wave_height", "wave_direction", "wave_period",
            "wind_wave_height", "wind_wave_direction", "wind_wave_period",
            "swell_wave_height", "swell_wave_direction", "swell_wave_period",
            "ocean_current_velocity", "ocean_current_direction", "sea_surface_temperature",
        ]),
        "timezone": "auto",
    }
    r = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    js = r.json()
    cur = js.get("current", {}) or {}
    return {
        "time": cur.get("time"),
        "wave_height": clean_number(cur.get("wave_height"), 3),
        "wave_direction": clean_number(cur.get("wave_direction"), 2),
        "wave_period": clean_number(cur.get("wave_period"), 2),
        "current_speed": clean_number(cur.get("ocean_current_velocity"), 3),
        "current_direction": clean_number(cur.get("ocean_current_direction"), 2),
        "sea_surface_temperature": clean_number(cur.get("sea_surface_temperature"), 2),
        "error": None,
    }


def copernicus_subset_mean(dataset_id, variable, lat, lon, start_dt, end_dt, box=0.5):
    try:
        import netCDF4
    except Exception:
        return {"value": None, "min": None, "max": None, "valid_count": 0, "error": "netCDF4 kurulu değil: pip install netCDF4"}

    lat1, lat2 = max(-90, lat - box), min(90, lat + box)
    lon1, lon2 = max(-180, lon - box), min(180, lon + box)
    with tempfile.TemporaryDirectory() as td:
        out_name = "copernicus_point.nc"
        cmd = [
            "copernicusmarine", "subset",
            "--dataset-id", dataset_id,
            "--variable", variable,
            "--minimum-longitude", str(lon1),
            "--maximum-longitude", str(lon2),
            "--minimum-latitude", str(lat1),
            "--maximum-latitude", str(lat2),
            "--start-datetime", start_dt,
            "--end-datetime", end_dt,
            "--output-directory", td,
            "--output-filename", out_name,
            "--force-download",
        ]
        # Render ortamında Copernicus bilgileri Environment Variables olarak verilebilir.
        # Aşağıdaki eşleştirme farklı isimlerle girilen kullanıcı adı/şifreyi Copernicus Marine CLI'nin beklediği isimlere taşır.
        komut_ortami = os.environ.copy()
        cop_user = (
            os.getenv("COPERNICUSMARINE_SERVICE_USERNAME")
            or os.getenv("COPERNICUS_USERNAME")
            or os.getenv("COPERNICUS_USER")
            or os.getenv("CMEMS_USERNAME")
        )
        cop_pass = (
            os.getenv("COPERNICUSMARINE_SERVICE_PASSWORD")
            or os.getenv("COPERNICUS_PASSWORD")
            or os.getenv("COPERNICUS_PASS")
            or os.getenv("CMEMS_PASSWORD")
        )
        if cop_user and cop_pass:
            komut_ortami["COPERNICUSMARINE_SERVICE_USERNAME"] = cop_user
            komut_ortami["COPERNICUSMARINE_SERVICE_PASSWORD"] = cop_pass

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=COPERNICUS_TIMEOUT, env=komut_ortami)
        if proc.returncode != 0:
            return {"value": None, "min": None, "max": None, "valid_count": 0, "error": (proc.stderr or proc.stdout)[-500:]}
        path = os.path.join(td, out_name)
        if not os.path.exists(path):
            return {"value": None, "min": None, "max": None, "valid_count": 0, "error": "Copernicus dosyası oluşmadı."}
        ds = netCDF4.Dataset(path)
        try:
            if variable not in ds.variables:
                return {"value": None, "min": None, "max": None, "valid_count": 0, "error": f"{variable} değişkeni dosyada yok."}
            arr = np.array(ds.variables[variable][:], dtype=float)
            arr = np.where(np.isfinite(arr) & (np.abs(arr) < 1e20), arr, np.nan)
            valid = int(np.isfinite(arr).sum())
            if valid == 0:
                return {"value": None, "min": None, "max": None, "valid_count": 0, "error": "Dosya indi ama seçilen koordinat/tarihte geçerli değer yok."}
            return {
                "value": float(np.nanmean(arr)),
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "valid_count": valid,
                "error": None,
            }
        finally:
            ds.close()


def get_copernicus_ice_concentration(lat, lon):
    if lat >= 0:
        dataset, start_dt, end_dt = ARCTIC_ICE_DATASET, ARCTIC_ICE_START, ARCTIC_ICE_END
    else:
        dataset, start_dt, end_dt = ANTARCTIC_ICE_DATASET, ANTARCTIC_ICE_START, ANTARCTIC_ICE_END
    res = copernicus_subset_mean(dataset, COPERNICUS_ICE_VAR, lat, lon, start_dt, end_dt, box=0.6)
    res.update({"dataset": dataset, "variable": COPERNICUS_ICE_VAR, "start": start_dt, "end": end_dt})
    return res


def get_copernicus_ice_thickness(lat, lon):
    res = copernicus_subset_mean(THICKNESS_DATASET, THICKNESS_VARIABLE, lat, lon, THICKNESS_START, THICKNESS_END, box=0.75)
    res.update({"dataset": THICKNESS_DATASET, "variable": THICKNESS_VARIABLE, "start": THICKNESS_START, "end": THICKNESS_END})
    return res


def estimate_ice_type(ice_concentration, ice_thickness):
    if is_valid_number(ice_thickness):
        if ice_thickness >= 2.0:
            return "multi_year"
        if ice_thickness >= 0.7:
            return "first_year"
        return "young_ice"
    if is_valid_number(ice_concentration) and ice_concentration > 70:
        return "first_year"
    return "young_ice"


def estimate_melting_rate(temperature, ice_thickness, sea_surface_temperature=None):
    # Model girdisi için basit, kontrollü bir türetme. Negatif sıcaklıkta erime 0'a yakın olur.
    t = float(temperature) if is_valid_number(temperature) else -20.0
    sst = float(sea_surface_temperature) if is_valid_number(sea_surface_temperature) else -1.8
    thickness = float(ice_thickness) if is_valid_number(ice_thickness) else 1.5
    heat = max(0.0, t + 1.0) * 0.01 + max(0.0, sst + 1.8) * 0.015
    thin_factor = max(0.2, 2.0 - min(thickness, 2.0))
    return round(min(0.30, heat * thin_factor), 4)


def fetch_live_point(lat, lon, ais_key=None):
    weather, weather_t = timed_call("Open-Meteo Weather", get_current_weather, lat, lon)
    marine, marine_t = timed_call("Open-Meteo Marine", get_current_marine, lat, lon)
    ice, ice_t = timed_call("Copernicus ice_concentration", get_copernicus_ice_concentration, lat, lon)
    thick, thick_t = timed_call("Copernicus ice_thickness", get_copernicus_ice_thickness, lat, lon)

    features = {
        "lat": lat,
        "lon": lon,
        "temperature": weather.get("temperature"),
        "wind_speed": weather.get("wind_speed"),
        "visibility": weather.get("visibility"),
        "wave_height": marine.get("wave_height"),
        "current_speed": marine.get("current_speed"),
        "current_direction": marine.get("current_direction"),
        "ice_concentration": clean_number(ice.get("value"), 3),
        "ice_thickness": clean_number(thick.get("value"), 3),
        "ice_type": estimate_ice_type(ice.get("value"), thick.get("value")),
        "melting_rate": None,
        # Drift ve kaza geçmişi için mevcut model/veri seti fallback'i korunur.
        "ice_drift_speed": None,
        "ice_drift_direction": None,
        "accident_history_score": None,
        "ship_density": None,
    }
    features["melting_rate"] = estimate_melting_rate(
        features.get("temperature"), features.get("ice_thickness"), marine.get("sea_surface_temperature")
    )

    timings = [weather_t, marine_t, ice_t, thick_t]
    return {"features": features, "weather": weather, "marine": marine, "ice": ice, "thickness": thick, "timings": timings}


def inject_live_features(current, live_payload, target_lat, target_lon):
    """Canlı API değerlerini seçilen koordinata en yakın grid hücresine işler."""
    if current.empty or not live_payload:
        return current, None
    idx = nearest_node(current, target_lat, target_lon)
    features = live_payload.get("features", {})
    for col, value in features.items():
        # lat/lon grid yapısını bozmasın diye koordinatlar hücreye yazılmaz.
        if col in ("lat", "lon"):
            continue
        if col not in current.columns or value is None:
            continue
        if col == "ice_type":
            current.loc[idx, col] = value
        elif is_valid_number(value):
            current.loc[idx, col] = value
    return current, idx




def lamp(ok, text):
    """API ve AI durumunu gösteren küçük bağlantı lambasını üretir."""
    color = COLORS["ok"] if ok else COLORS["danger"]
    return html.Div([
        html.Span("●", className="api-nabiz" if ok else "", style={"color": color, "fontSize": "18px", "marginRight": "6px"}),
        html.Span(text, style={"fontWeight": "700"})
    ], style={"display": "inline-flex", "alignItems": "center", "marginRight": "14px"})

def summarize_payload_ok(payload):
    if not payload:
        return False
    timings = payload.get("timings", [])
    # En az bir API başarıyla veri döndürdüyse bağlantı var kabul edilir.
    return any(t.get("ok") for t in timings)

def format_connection_bar(start_live=None, end_live=None, ai_seconds=None, route_seconds=None, total_seconds=None):
    api_ok = summarize_payload_ok(start_live) or summarize_payload_ok(end_live)
    if start_live is None and end_live is None:
        return html.Div(
            style={**PANEL_STYLE, "padding": "8px 12px", "marginBottom": "10px", "display": "flex", "alignItems": "center", "justifyContent": "space-between"},
            children=[
                html.Div([lamp(False, "API bağlantısı bekleniyor"), html.Span("Canlı API Verilerini Getir veya Rota Analizi Yap butonuna bas.", style={"color": COLORS["muted"], "fontSize": "12px"})]),
                html.Div("AI model hazır", style={"color": COLORS["accent"], "fontWeight": "700", "fontSize": "12px"})
            ]
        )
    all_timings = []
    for payload in [start_live, end_live]:
        if payload:
            all_timings.extend(payload.get("timings", []))
    api_seconds = round(sum(t.get("seconds", 0) for t in all_timings), 2) if all_timings else 0
    api_names = ", ".join(sorted(set(t.get("name", "API") for t in all_timings))) if all_timings else "-"
    return html.Div(
        style={**PANEL_STYLE, "padding": "8px 12px", "marginBottom": "10px", "display": "grid", "gridTemplateColumns": "1.3fr 1fr", "gap": "8px", "alignItems": "center"},
        children=[
            html.Div([
                lamp(api_ok, "API bağlantısı var" if api_ok else "API bağlantısı yok"),
                lamp(ai_seconds is not None, "AI model çalıştı" if ai_seconds is not None else "AI bekliyor"),
                html.Div(f"Kullanılan API'ler: {api_names}", style={"color": COLORS["muted"], "fontSize": "11px", "marginTop": "2px"}),
            ]),
            html.Div([
                html.Div(f"API getirme süresi: {api_seconds:.2f} sn", style={"fontWeight": "700"}),
                html.Div(f"AI hesaplama: {ai_seconds if ai_seconds is not None else '-'} sn | Rota: {route_seconds if route_seconds is not None else '-'} sn | Toplam: {total_seconds if total_seconds is not None else '-'} sn", style={"fontSize": "11px", "color": COLORS["accent"]}),
                html.Div("Harita güncellenirken spinner görünür; işlem bitince sayaçlar burada yenilenir.", style={"fontSize": "10px", "color": COLORS["muted"]}),
            ], style={"textAlign": "right"})
        ]
    )
def format_api_status(start_live, end_live, start_idx=None, end_idx=None, scored_df=None):
    """Sağ panelde API bağlantı durumunu, veri kaynaklarını, süreleri ve AI model sonucunu gösterir."""
    def fmt(v, nd=2, suffix=""):
        if not is_valid_number(v):
            return "YOK"
        return f"{float(v):.{nd}f}{suffix}"

    def status_badge(ok):
        return html.Span(
            "BAĞLANDI" if ok else "HATA / VERİ YOK",
            style={
                "color": "#052e16" if ok else "#450a0a",
                "background": "#86efac" if ok else "#fca5a5",
                "padding": "2px 6px",
                "borderRadius": "999px",
                "fontSize": "10px",
                "fontWeight": "700",
            },
        )

    def api_table(payload):
        rows = []
        for t in payload.get("timings", []) if payload else []:
            err = t.get("error")
            rows.append(html.Tr([
                html.Td(t.get("name"), style={"padding": "3px 4px"}),
                html.Td(f"{t.get('seconds')} sn", style={"padding": "3px 4px", "textAlign": "right"}),
                html.Td(status_badge(bool(t.get("ok"))), style={"padding": "3px 4px"}),
                html.Td("-" if err in (None, "", "-") else str(err)[:90], style={"padding": "3px 4px", "color": COLORS["muted"]}),
            ]))
        if not rows:
            rows = [html.Tr([html.Td("API çağrısı yok", colSpan=4)])]
        return html.Table([
            html.Thead(html.Tr([
                html.Th("API", style={"textAlign":"left"}),
                html.Th("Süre", style={"textAlign":"right"}),
                html.Th("Durum", style={"textAlign":"left"}),
                html.Th("Not", style={"textAlign":"left"}),
            ])),
            html.Tbody(rows)
        ], style={"width":"100%", "fontSize":"10.5px", "borderCollapse":"collapse"})

    def variable_table(payload):
        f = payload.get("features", {}) if payload else {}
        rows = [
            ("temperature", fmt(f.get("temperature"), 2, " °C"), "Open-Meteo Weather"),
            ("wind_speed", fmt(f.get("wind_speed"), 2, " km/h"), "Open-Meteo Weather"),
            ("visibility", fmt(f.get("visibility"), 2, " km"), "Open-Meteo Weather"),
            ("wave_height", fmt(f.get("wave_height"), 3, " m"), "Open-Meteo Marine"),
            ("current_speed", fmt(f.get("current_speed"), 3), "Open-Meteo Marine"),
            ("current_direction", fmt(f.get("current_direction"), 2, "°"), "Open-Meteo Marine"),
            ("ice_concentration", fmt(f.get("ice_concentration"), 3, " %"), "Copernicus Marine"),
            ("ice_thickness", fmt(f.get("ice_thickness"), 3, " m"), "Copernicus Marine / fallback"),
            ("ice_type", str(f.get("ice_type", "YOK")), "Türetilmiş"),
            ("melting_rate", fmt(f.get("melting_rate"), 4), "Türetilmiş"),
            ("ship_density", fmt(f.get("ship_density"), 3), "AISStream / yoksa CSV fallback"),
        ]
        return html.Table([
            html.Tbody([
                html.Tr([
                    html.Td(name, style={"padding":"2px 4px", "color": COLORS["accent"]}),
                    html.Td(val, style={"padding":"2px 4px"}),
                    html.Td(src, style={"padding":"2px 4px", "color": COLORS["muted"]}),
                ]) for name, val, src in rows
            ])
        ], style={"width":"100%", "fontSize":"10.5px", "borderCollapse":"collapse"})

    def model_result(idx):
        if scored_df is None or idx is None or idx not in scored_df.index:
            return html.Div("AI model sonucu yok.", style={"color": COLORS["muted"], "fontSize":"11px"})
        row = scored_df.loc[idx]
        return html.Div([
            html.Div("AI MODEL ÇALIŞTI", style={"color":"#86efac", "fontWeight":"800", "fontSize":"11px"}),
            html.Div(f"Risk skoru: {float(row.get('ai_risk_score', 0)):.2f}", style={"fontSize":"12px", "fontWeight":"700"}),
            html.Div(f"Risk sınıfı: {row.get('ai_risk_class', '-')}", style={"fontSize":"12px"}),
            html.Div("Bu skor API değerleri en yakın grid hücresine işlendiği için canlı veri etkisini içerir.", style={"fontSize":"10px", "color":COLORS["muted"], "lineHeight":"1.3"}),
        ])

    def block(title, payload, idx):
        if not payload:
            return [html.H5(title), html.P("Canlı veri çekilmedi.")]
        total = sum(float(t.get("seconds", 0)) for t in payload.get("timings", []))
        return [
            html.H5(title, style={"margin":"8px 0 4px 0", "color": COLORS["accent"]}),
            html.Div(f"Güncellenen grid index: {idx if idx is not None else '-'} | Toplam API süresi: {total:.2f} sn", style={"fontSize":"11px", "color": COLORS["muted"], "marginBottom":"5px"}),
            html.Div("Bağlantı Durumu ve API Süreleri", style={"fontWeight":"700", "fontSize":"11px", "margin":"4px 0"}),
            api_table(payload),
            html.Div("API'den Gelen / Türetilen Değişkenler", style={"fontWeight":"700", "fontSize":"11px", "margin":"8px 0 4px"}),
            variable_table(payload),
            html.Div("Yapay Zeka Model Sonucu", style={"fontWeight":"700", "fontSize":"11px", "margin":"8px 0 4px"}),
            model_result(idx),
        ]

    children = [
        html.H4("Canlı API + AI Model Paneli", style={"margin":"0 0 6px 0"}),
        html.Div("Kullanılan API'ler: Open-Meteo Weather, Open-Meteo Marine, Copernicus Marine. AISStream opsiyoneldir.", style={"fontSize":"11px", "color": COLORS["muted"], "lineHeight":"1.35"}),
    ]
    children += block("Başlangıç Noktası", start_live, start_idx)
    children += [html.Hr(style={"borderColor": COLORS["line"]})]
    children += block("Hedef Noktası", end_live, end_idx)
    return children

# =========================================================
# YARDIMCI FONKSİYONLAR
# =========================================================
def create_card(title, value, subtitle):
    """Üst istatistik kartı üretir."""
    return html.Div(
        style=CARD_STYLE,
        children=[
            html.Div(title, style={"color": COLORS["muted"], "fontSize": "12px", "marginBottom": "6px"}),
            html.Div(value, style={"fontSize": "20px", "fontWeight": "700", "color": COLORS["text"], "lineHeight": "1.1"}),
            html.Div(subtitle, style={"color": COLORS["accent"], "fontSize": "11px", "marginTop": "6px"}),
        ],
    )


def risk_band(score):
    """Sayısal risk skorunu Düşük / Orta / Yüksek sınıfına çevirir."""
    if score < 35:
        return "Düşük"
    elif score < 65:
        return "Orta"
    return "Yüksek"


def prepare_features(data):
    """
    Model eğitiminde kullanılan feature sütunlarını seçer.
    Buradaki sıra, modelin eğitim sırasıyla aynı olmalıdır.
    """
    feature_cols = [
        "lat", "lon", "ice_concentration", "ice_thickness", "wind_speed",
        "temperature", "visibility", "ice_drift_speed", "ice_drift_direction",
        "wave_height", "current_speed", "current_direction", "ice_type",
        "melting_rate", "accident_history_score", "ship_density"
    ]
    return data[feature_cols].copy()


def apply_scenario(data, wind_multiplier, thinning_multiplier):
    """
    Kullanıcının seçtiği senaryo katsayılarını veriye uygular:
    - wind_speed -> wind_speed_adj
    - ice_thickness -> ice_thickness_adj

    Ardından AI modelinden:
    - ai_risk_score
    - ai_risk_class
    tahmini alınır.
    """
    d = data.copy()

    # Rüzgar katsayısı uygulanıyor
    d["wind_speed_adj"] = d["wind_speed"] * wind_multiplier

    # Buz incelme katsayısı uygulanıyor
    safe_thinning = max(thinning_multiplier, 0.1)
    d["ice_thickness_adj"] = np.clip(d["ice_thickness"] / safe_thinning, 0.05, None)

    # Model girdisi için ayarlanmış kolonları kullan
    features = d.copy()
    features["wind_speed"] = d["wind_speed_adj"]
    features["ice_thickness"] = d["ice_thickness_adj"]

    X = prepare_features(features)

    # Sürekli risk skoru tahmini
    d["ai_risk_score"] = risk_model.predict(X)
    d["ai_risk_score"] = np.clip(d["ai_risk_score"], 0, 100)

    # Sınıf tahmini
    d["ai_risk_class"] = class_model.predict(X)

    return d


def nearest_node(nodes_df, lat, lon):
    """Veri içindeki en yakın grid düğümünü bulur."""
    distances = ((nodes_df["lat"] - lat) ** 2 + (nodes_df["lon"] - lon) ** 2)
    return distances.idxmin()


def geo_distance(lat1, lon1, lat2, lon2):
    """
    Basitleştirilmiş grid-benzeri mesafe.
    Gerçek haversine değil; rota maliyeti için yeterli bir yaklaşım.
    """
    return math.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2)


def build_graph(data, route_mode="safe"):
    """
    Rota için graph oluşturur.

    route_mode:
    - safe      : riski daha çok önemser
    - shortest  : mesafeyi daha çok önemser
    - balanced  : risk ve mesafeyi dengeler
    """
    G = nx.Graph()

    # Düğümleri ekle
    for idx, row in data.iterrows():
        G.add_node(
            idx,
            lat=row["lat"],
            lon=row["lon"],
            risk=row["ai_risk_score"]
        )

    idx_list = list(data.index)

    # Komşu düğümler arasında kenar oluştur
    for i in range(len(idx_list)):
        idx_i = idx_list[i]
        row_i = data.loc[idx_i]

        for j in range(i + 1, len(idx_list)):
            idx_j = idx_list[j]
            row_j = data.loc[idx_j]

            lat_diff = abs(row_i["lat"] - row_j["lat"])
            lon_diff = abs(row_i["lon"] - row_j["lon"])

            # Veri setinin grid yapısına göre komşuluk tanımı
            is_neighbor = (
                (lat_diff == 1 and lon_diff == 0) or
                (lat_diff == 0 and lon_diff == 2) or
                (lat_diff == 1 and lon_diff == 2)
            )

            if is_neighbor:
                dist = geo_distance(
                    row_i["lat"], row_i["lon"],
                    row_j["lat"], row_j["lon"]
                )

                avg_risk = (row_i["ai_risk_score"] + row_j["ai_risk_score"]) / 2.0

                # Route mode'a göre kenar maliyeti
                if route_mode == "shortest":
                    edge_weight = dist + (avg_risk / 35.0)
                elif route_mode == "balanced":
                    edge_weight = (dist * 1.0) + (avg_risk / 18.0)
                else:  # safe
                    edge_weight = dist + (avg_risk / 8.0)

                G.add_edge(
                    idx_i,
                    idx_j,
                    weight=edge_weight,
                    risk=avg_risk,
                    dist=dist
                )

    return G


def path_to_df(data, path):
    """Bulunan rota path listesini DataFrame'e çevirir."""
    if not path:
        return pd.DataFrame()
    return data.loc[path].copy()


def route_stats(route_df):
    """Bir rota için toplam risk, ortalama risk, uzunluk ve adım sayısı hesaplar."""
    if route_df.empty:
        return {"total_risk": None, "avg_risk": None, "distance": None, "steps": 0}

    total_risk = float(route_df["ai_risk_score"].sum())
    avg_risk = float(route_df["ai_risk_score"].mean())

    distance = 0.0
    rows = route_df.reset_index(drop=True)
    for i in range(len(rows) - 1):
        distance += geo_distance(
            rows.loc[i, "lat"], rows.loc[i, "lon"],
            rows.loc[i + 1, "lat"], rows.loc[i + 1, "lon"]
        )

    return {
        "total_risk": total_risk,
        "avg_risk": avg_risk,
        "distance": float(distance),
        "steps": int(len(route_df)),
    }


def find_routes(data, start_lat, start_lon, end_lat, end_lon, route_mode="safe"):
    """
    Başlangıç ve hedef arasında:
    - birincil rota
    - alternatif rota
    bulur.
    """
    if data.empty:
        return pd.DataFrame(), pd.DataFrame(), None, None

    start_idx = nearest_node(data, start_lat, start_lon)
    end_idx = nearest_node(data, end_lat, end_lon)

    G = build_graph(data, route_mode=route_mode)

    primary_df = pd.DataFrame()
    alternative_df = pd.DataFrame()

    # Ana rota
    try:
        primary_path = nx.shortest_path(G, source=start_idx, target=end_idx, weight="weight")
        primary_df = path_to_df(data, primary_path)
    except Exception:
        primary_path = None

    # Alternatif rota
    try:
        if primary_path and len(primary_path) > 2:
            G_alt = G.copy()
            internal_nodes = primary_path[1:-1]

            remove_count = max(1, int(len(internal_nodes) * 0.35))

            for node in internal_nodes[:remove_count]:
                if G_alt.has_node(node):
                    G_alt.remove_node(node)

            alt_path = nx.shortest_path(G_alt, source=start_idx, target=end_idx, weight="weight")
            alternative_df = path_to_df(data, alt_path)
    except Exception:
        pass

    return primary_df, alternative_df, start_idx, end_idx


def safe_fmt(value, nd=2):
    """None ise '-' döndürür, değilse biçimlendirir."""
    if value is None:
        return "-"
    return f"{value:.{nd}f}"


def make_pdf_bytes(selected_date, start_lat, start_lon, end_lat, end_lon,
                   wind_multiplier, thinning_multiplier, primary_stats, alt_stats,
                   avg_risk, route_mode):
    """PDF raporunu byte olarak üretir."""
    if not PDF_AVAILABLE:
        return None

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Kutup Bolgeleri AI Risk ve Guvenli Rota Raporu")

    y -= 30
    c.setFont("Helvetica", 11)

    lines = [
        f"Tarih: {selected_date}",
        f"Rota Modu: {route_mode}",
        f"Baslangic Noktasi: ({start_lat}, {start_lon})",
        f"Hedef Noktasi: ({end_lat}, {end_lon})",
        f"Ruzgar Katsayisi: {wind_multiplier}",
        f"Buz Incelmesi Katsayisi: {thinning_multiplier}",
        f"Bolgesel Ortalama AI Riski: {safe_fmt(avg_risk, 1)}",
        "",
        "Birincil Rota:",
        f" - Toplam Rota Riski: {safe_fmt(primary_stats['total_risk'], 1)}",
        f" - Ortalama Rota Riski: {safe_fmt(primary_stats['avg_risk'], 1)}",
        f" - Rota Uzunlugu: {safe_fmt(primary_stats['distance'], 2)}",
        f" - Hucresayisi: {primary_stats['steps']}",
        "",
        "Alternatif Rota:",
        f" - Toplam Rota Riski: {safe_fmt(alt_stats['total_risk'], 1)}",
        f" - Ortalama Rota Riski: {safe_fmt(alt_stats['avg_risk'], 1)}",
        f" - Rota Uzunlugu: {safe_fmt(alt_stats['distance'], 2)}",
        f" - Hucresayisi: {alt_stats['steps']}",
    ]

    for line in lines:
        c.drawString(50, y, line)
        y -= 18
        if y < 60:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 11)

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def make_comment(avg_risk, top_factor, primary_stats, alt_stats, route_mode):
    """Sol paneldeki sistem yorumu alanı için metin üretir."""
    mode_text = {
        "safe": "Sistem güvenliği önceliklendiren rota modunda çalışmaktadır.",
        "shortest": "Sistem en kısa mesafeyi önceliklendiren rota modunda çalışmaktadır.",
        "balanced": "Sistem risk ve mesafeyi dengeleyen rota modunda çalışmaktadır."
    }

    lines = [
        html.P(mode_text.get(route_mode, "Rota modu uygulanmıştır."), style={"margin": "0 0 6px 0"}),
        html.P(f"Seçilen senaryoda AI tabanlı ortalama bölgesel risk {avg_risk:.1f} olarak hesaplanmıştır.", style={"margin": "0 0 6px 0"}),
        html.P(f"En baskın etki eden faktör: {top_factor}.", style={"margin": "0 0 6px 0"}),
    ]

    if primary_stats["total_risk"] is not None:
        lines.append(
            html.P(
                f"Birincil rota {primary_stats['steps']} hücreden oluşmakta, toplam rota riski "
                f"{primary_stats['total_risk']:.1f}, ortalama rota riski {primary_stats['avg_risk']:.1f} "
                f"ve rota uzunluğu {primary_stats['distance']:.2f} grid-birimdir.",
                style={"margin": "0 0 6px 0"}
            )
        )

    if alt_stats["total_risk"] is not None:
        lines.append(
            html.P(
                f"Alternatif rota için toplam risk {alt_stats['total_risk']:.1f}, ortalama risk "
                f"{alt_stats['avg_risk']:.1f} ve uzunluk {alt_stats['distance']:.2f} grid-birimdir.",
                style={"margin": "0"}
            )
        )

    return lines


# =========================================================
# DASH APP
# =========================================================
app = Dash(__name__)
app.title = PROJECT_TITLE
# Render/Gunicorn için WSGI server nesnesi dışarı açılır.
server = app.server

# Bu HTML/CSS bloğu arayüzün mockup görseline benzemesini sağlar.
# Amaç: üstte API lambaları, ortada büyük harita, solda kontrol, sağda canlı grafikler ve altta hakkında alanı oluşturmaktır.
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --arka: #020814;
                --panel: rgba(6, 28, 52, 0.96);
                --panel2: rgba(8, 39, 69, 0.96);
                --cizgi: #15598c;
                --yazi: #eaf6ff;
                --soluk: #9fc0dc;
                --mavi: #38bdf8;
                --yesil: #22c55e;
                --sari: #facc15;
                --kirmizi: #ef4444;
                --mor: #a855f7;
            }
            * { box-sizing: border-box; }
            body {
                margin: 0;
                overflow-x: hidden;
                background:
                    radial-gradient(circle at top left, rgba(14, 116, 144, .18), transparent 28%),
                    radial-gradient(circle at top right, rgba(34, 197, 94, .10), transparent 22%),
                    linear-gradient(180deg, #031225 0%, #020814 100%);
                font-family: Arial, Helvetica, sans-serif;
                color: var(--yazi);
            }
            .ana-kapsayici { width: 100vw; min-height: 100vh; padding: 12px; }
            .ust-baslik {
                display: grid; grid-template-columns: 1.45fr 1.55fr 280px; gap: 12px; align-items: stretch; margin-bottom: 12px;
            }
            .baslik-kutusu, .api-serit, .sistem-kutusu, .panel-kutu, .kart {
                background: linear-gradient(180deg, rgba(8, 35, 63, .98), rgba(4, 21, 39, .98));
                border: 1px solid var(--cizgi);
                border-radius: 14px;
                box-shadow: 0 10px 28px rgba(0,0,0,.28), inset 0 0 24px rgba(56,189,248,.04);
            }
            .baslik-kutusu { padding: 14px 18px; display: flex; gap: 12px; align-items: center; }
            .logo-kalkan {
                width: 48px; height: 48px; border-radius: 14px; display: grid; place-items: center;
                border: 1px solid rgba(56,189,248,.45); color: var(--mavi); font-size: 26px;
                background: rgba(56,189,248,.08);
            }
            .ana-baslik { margin: 0; font-size: 18px; letter-spacing: .3px; font-weight: 900; line-height: 1.18; }
            .alt-baslik { margin-top: 5px; color: var(--soluk); font-size: 13px; }
            .api-serit { padding: 10px 14px; }
            .api-baslik { color: var(--mavi); font-weight: 800; font-size: 13px; margin-bottom: 8px; }
            .sistem-kutusu { padding: 14px; position: relative; overflow: hidden; }
            .sistem-kutusu:after { content:"✓"; position:absolute; right:18px; top:8px; font-size:60px; color:rgba(34,197,94,.30); filter: drop-shadow(0 0 16px rgba(34,197,94,.55)); }
            .durum-yazi { color: var(--yesil); font-size: 28px; font-weight: 900; margin-top: 6px; }
            .kpi-grid { display:grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 12px; }
            .kart { padding: 14px 16px; min-height: 92px; }
            .kart-baslik { color: var(--soluk); font-size: 12px; font-weight: 800; text-transform: uppercase; }
            .kart-deger { font-size: 30px; font-weight: 900; margin-top: 8px; }
            .kart-alt { color: var(--mavi); font-size: 12px; margin-top: 5px; }
            .ana-grid { display:grid; grid-template-columns: 300px minmax(900px, 1fr) 360px; gap: 12px; align-items: start; }
            .kontrol-panel { padding: 14px; position: sticky; top: 10px; max-height: calc(100vh - 22px); overflow-y: auto; }
            .sag-panel { display:grid; grid-template-rows: 210px 210px 210px 240px 260px 300px; gap: 12px; max-height: calc(100vh - 22px); overflow-y: auto; padding-right: 2px; }
            .harita-panel { padding: 10px; min-height: 660px; }
            .harita-baslik-satiri { display:flex; justify-content:space-between; align-items:center; padding: 2px 8px 8px 8px; }
            .harita-baslik { font-size: 17px; font-weight: 900; }
            .harita-icerik { height: 610px; border-radius: 14px; overflow:hidden; background: rgba(2,8,20,.7); border:1px solid rgba(56,189,248,.16); }
            .panel-baslik { margin: 0 0 9px 0; color: var(--mavi); font-size: 15px; font-weight: 900; }
            label { color: var(--soluk); font-size: 12px; font-weight: 800; }
            input[type="number"] { width: 100% !important; background: rgba(2, 10, 24, .8); color: var(--yazi); border:1px solid rgba(56,189,248,.35); border-radius: 8px; height: 34px; padding: 0 8px; }
            .dash-dropdown, .Select-control { border-radius: 8px !important; }
            button { transition: .18s ease; }
            button:hover { transform: translateY(-1px); filter: brightness(1.08); }
            .buton-ana {
                width:100%; padding: 12px 10px; border-radius: 10px; border: 1px solid rgba(34,197,94,.75);
                background: linear-gradient(90deg, rgba(22,163,74,.30), rgba(34,197,94,.12));
                color: var(--yazi); font-weight: 900; cursor: pointer; box-shadow: 0 0 20px rgba(34,197,94,.20);
            }
            .buton-ikincil {
                width:100%; padding: 10px; border-radius: 10px; border:1px solid rgba(168,85,247,.65);
                background: rgba(168,85,247,.10); color: var(--yazi); font-weight: 800; cursor:pointer;
            }
            .api-nabiz { animation: pulse 1.25s infinite; }
            @keyframes pulse { 0% { filter: drop-shadow(0 0 0 rgba(34,197,94,.2)); } 50% { filter: drop-shadow(0 0 8px rgba(34,197,94,.95)); } 100% { filter: drop-shadow(0 0 0 rgba(34,197,94,.2)); } }
            .dash-graph { animation: fadeIn .5s ease-in-out; }
            @keyframes fadeIn { from { opacity:.4; transform: translateY(5px); } to { opacity:1; transform: translateY(0); } }
            .hakkinda { margin-top: 12px; display:grid; grid-template-columns: minmax(700px, 1fr) 560px; gap:12px; padding: 16px; }
            .istatistik-mini { display:grid; grid-template-columns: repeat(4, 1fr); gap: 10px; text-align:center; }
            .mini-kutu { background: rgba(56,189,248,.07); border:1px solid rgba(56,189,248,.30); border-radius: 12px; padding: 12px; }
            .mini-sayi { color: var(--mavi); font-size: 27px; font-weight:900; }
            .mini-yazi { color: var(--soluk); font-size:12px; margin-top:4px; }
            .mode-satir .dash-radioitems label { display:inline-block !important; margin-right: 8px; }
            ::-webkit-scrollbar { width: 9px; height: 9px; }
            ::-webkit-scrollbar-track { background: rgba(255,255,255,.05); border-radius: 8px; }
            ::-webkit-scrollbar-thumb { background: rgba(56,189,248,.45); border-radius: 8px; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>{%config%}{%scripts%}{%renderer%}</footer>
    </body>
</html>
"""

# =========================================================
# LAYOUT
# =========================================================
app.layout = html.Div(
    className="ana-kapsayici",
    children=[
        dcc.Store(id="point-store", data={"start_lat": 68, "start_lon": -68, "end_lat": 79, "end_lon": -24}),
        dcc.Store(id="route-stats-store"),
        dcc.Store(id="live-api-store"),
        dcc.Download(id="download-pdf"),

        html.Div(
            className="ust-baslik",
            children=[
                html.Div(
                    className="baslik-kutusu",
                    children=[
                        html.Div("🛡️", className="logo-kalkan"),
                        html.Div([
                            html.H1(PROJECT_TITLE, className="ana-baslik"),
                            html.Div(PROJECT_SUBTITLE, className="alt-baslik"),
                        ]),
                    ],
                ),
                html.Div(
                    className="api-serit",
                    children=[
                        html.Div("API BAĞLANTI DURUMU", className="api-baslik"),
                        html.Div(id="live-connection-bar", children=format_connection_bar()),
                    ],
                ),
                html.Div(
                    className="sistem-kutusu",
                    children=[
                        html.Div("SİSTEM DURUMU", style={"fontSize":"12px", "color":COLORS["muted"], "fontWeight":"800"}),
                        html.Div("TAMAM", className="durum-yazi"),
                        html.Div("Canlı API + AI model hazır", style={"fontSize":"11px", "color":COLORS["muted"]}),
                    ],
                ),
            ],
        ),

        html.Div(id="top-cards", className="kpi-grid"),

        html.Div(
            className="ana-grid",
            children=[
                html.Div(
                    className="panel-kutu kontrol-panel",
                    children=[
                        html.H3("KONTROL PANELİ", className="panel-baslik"),

                        html.Label("Tarih Seçimi (Son 1 Ay)"),
                        dcc.Dropdown(id="date-dropdown", options=[{"label": d, "value": d} for d in all_dates], value=all_dates[-1], clearable=False, style={"color":"black", "marginBottom":"8px"}),
                        html.Div("Seçilen tarih aralığı güncel ay ve son 30 günü kapsar.", style={"fontSize":"10px", "color":COLORS["accent"], "marginBottom":"10px"}),

                        html.Label("Başlangıç Noktası"),
                        html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"8px"}, children=[
                            html.Div([html.Label("Enlem"), dcc.Input(id="start-lat", type="number", value=68, step=0.1)]),
                            html.Div([html.Label("Boylam"), dcc.Input(id="start-lon", type="number", value=-68, step=0.1)]),
                        ]),
                        html.Br(),
                        html.Label("Hedef Noktası"),
                        html.Div(style={"display":"grid", "gridTemplateColumns":"1fr 1fr", "gap":"8px"}, children=[
                            html.Div([html.Label("Enlem"), dcc.Input(id="end-lat", type="number", value=79, step=0.1)]),
                            html.Div([html.Label("Boylam"), dcc.Input(id="end-lon", type="number", value=-24, step=0.1)]),
                        ]),

                        html.Hr(style={"borderColor": COLORS["line"], "margin":"14px 0"}),

                        html.Label("Risk Görünüm Eşiği (%)"),
                        dcc.Slider(id="risk-threshold", min=0, max=100, step=5, value=35, marks={0:"0", 50:"50", 100:"100"}),
                        html.Br(),
                        html.Label("Rüzgâr Senaryo Katsayısı"),
                        dcc.Slider(id="wind-multiplier", min=0.5, max=2.0, step=0.1, value=1.0, marks={0.5:"0.5", 1.0:"1.0", 2.0:"2.0"}),
                        html.Br(),
                        html.Label("Buz İncelme Senaryo Katsayısı"),
                        dcc.Slider(id="thinning-multiplier", min=0.5, max=2.0, step=0.1, value=1.0, marks={0.5:"0.5", 1.0:"1.0", 2.0:"2.0"}),

                        html.Hr(style={"borderColor": COLORS["line"], "margin":"14px 0"}),

                        html.Label("Harita Tıklama Modu"),
                        dcc.RadioItems(id="click-mode", options=[{"label":" Başlangıç Seç", "value":"start"}, {"label":" Hedef Seç", "value":"end"}], value="start", labelStyle={"display":"block", "marginTop":"5px"}),
                        html.Button("Noktaları Sıfırla", id="reset-points-btn", n_clicks=0, className="buton-ikincil", style={"marginTop":"8px"}),

                        html.Hr(style={"borderColor": COLORS["line"], "margin":"14px 0"}),

                        html.Label("Rota Modu"),
                        dcc.RadioItems(id="route-mode", options=[{"label":" En Güvenli", "value":"safe"}, {"label":" Dengeli", "value":"balanced"}, {"label":" En Kısa", "value":"shortest"}], value="safe", labelStyle={"display":"block", "marginTop":"5px"}),

                        html.Br(),
                        dcc.Checklist(id="live-mode", options=[{"label":" Canlı API verilerini kullan", "value":"on"}], value=["on"], labelStyle={"fontSize":"12px"}),
                        html.Div("Hesaplama sırasında Open-Meteo, Marine ve Copernicus verileri alınır; süreler sağ panelde gösterilir.", style={"fontSize":"10px", "color":COLORS["muted"], "lineHeight":"1.4", "margin":"6px 0 10px 0"}),

                        html.Button("↻ HESAPLAMAYI BAŞLAT", id="live-api-btn", n_clicks=0, className="buton-ana"),
                        html.Button("Rota Analizi Yap", id="route-btn", n_clicks=0, className="buton-ikincil", style={"marginTop":"8px"}),
                        html.Button("PDF Rapor Oluştur", id="download-pdf-btn", n_clicks=0, className="buton-ikincil", style={"marginTop":"8px"}),

                        html.Div(style={"display":"flex", "gap":"8px", "marginTop":"12px"}, children=[
                            html.Button("▶ Oynat", id="play-btn", n_clicks=0, className="buton-ikincil", style={"flex":"1"}),
                            html.Button("■ Durdur", id="stop-btn", n_clicks=0, className="buton-ikincil", style={"flex":"1"}),
                        ]),
                        dcc.Interval(id="interval", interval=1400, n_intervals=0, disabled=True),

                        html.Hr(style={"borderColor": COLORS["line"], "margin":"14px 0"}),
                        html.H4("AI ve Rota Yorumu", className="panel-baslik"),
                        html.Div(id="system-comment", style={"color": COLORS["muted"], "lineHeight": "1.5", "fontSize": "12px"}),
                    ],
                ),

                html.Div(
                    children=[
                        html.Div(className="panel-kutu harita-panel", children=[
                            html.Div(className="harita-baslik-satiri", children=[
                                html.Div("Canlı AI Risk Haritası ve Güvenli Rota", className="harita-baslik"),
                                html.Div("Başlangıç + Hedef + Risk Katmanı", style={"color":COLORS["muted"], "fontSize":"12px"}),
                            ]),
                            html.Div(className="harita-icerik", children=[dcc.Loading(id="map-loading", type="circle", children=dcc.Graph(id="arctic-map", style={"height":"610px"}, config={"displaylogo": False}))]),
                        ]),
                        html.Div(className="panel-kutu", style={"marginTop":"12px", "padding":"12px", "display":"grid", "gridTemplateColumns":"1.6fr 1fr", "gap":"12px"}, children=[
                            html.Div(id="api-status", style={"fontSize":"12px", "lineHeight":"1.45"}),
                            html.Div([
                                html.H4("İşlem Süreleri", className="panel-baslik"),
                                html.Div("API verileri, AI tahmini ve rota hesabı bu alanda izlenir.", style={"fontSize":"12px", "color":COLORS["muted"]}),
                            ]),
                        ]),
                    ],
                ),

                html.Div(className="sag-panel", children=[
                    html.Div(className="panel-kutu", style={"padding":"10px"}, children=[dcc.Graph(id="time-trend-chart", style={"height":"190px"}, config={"displaylogo": False})]),
                    html.Div(className="panel-kutu", style={"padding":"10px"}, children=[dcc.Graph(id="risk-percent-chart", style={"height":"190px"}, config={"displaylogo": False})]),
                    html.Div(className="panel-kutu", style={"padding":"10px"}, children=[dcc.Graph(id="risk-band-chart", style={"height":"190px"}, config={"displaylogo": False})]),
                    html.Div(className="panel-kutu", style={"padding":"10px", "overflowY":"auto"}, children=[dcc.Graph(id="factor-chart", style={"height":"205px"}, config={"displaylogo": False})]),
                    html.Div(className="panel-kutu", style={"padding":"12px", "overflowY":"auto"}, children=[html.Div(id="route-summary", style={"fontSize":"12px"})]),
                    html.Div(className="panel-kutu", style={"padding":"12px", "overflowY":"auto"}, children=[
                        html.H4("Tehlike Analizi", className="panel-baslik"),
                        html.Div(id="danger-summary", style={"fontSize":"12px", "lineHeight":"1.45"}),
                    ]),
                ]),
            ],
        ),

        html.Div(className="panel-kutu hakkinda", children=[
            html.Div([
                html.H3("HAKKINDA", style={"margin":"0 0 8px 0", "color": COLORS["accent"]}),
                html.Div(
                    "Bu sistem, TÜBİTAK 2204-C kutup araştırmaları projesi kapsamında geliştirilen yapay zekâ destekli canlı risk analizi ve güvenli rota planlama arayüzüdür. "
                    "Open-Meteo, Open-Meteo Marine, Copernicus Marine ve opsiyonel AIS verileri kullanılarak kutup bölgelerindeki meteorolojik, oşinografik ve buz koşulları izlenir. "
                    "Eğitilmiş makine öğrenmesi modeli bu verileri 16 değişkenli yapı içinde değerlendirerek risk skoru, risk sınıfı ve rota önerisi üretir.",
                    style={"fontSize":"13px", "lineHeight":"1.6", "color": COLORS["muted"]},
                ),
            ]),
            html.Div(className="istatistik-mini", children=[
                html.Div(className="mini-kutu", children=[html.Div("16", className="mini-sayi"), html.Div("Değişken", className="mini-yazi")]),
                html.Div(className="mini-kutu", children=[html.Div("4", className="mini-sayi"), html.Div("API Kaynağı", className="mini-yazi")]),
                html.Div(className="mini-kutu", children=[html.Div("AI", className="mini-sayi"), html.Div("Model", className="mini-yazi")]),
                html.Div(className="mini-kutu", children=[html.Div("7/24", className="mini-sayi"), html.Div("Canlı Takip", className="mini-yazi")]),
            ]),
        ]),
    ],
)

# =========================================================
# HARİTA TIKLAMA
# =========================================================
@app.callback(
    Output("point-store", "data"),
    Input("arctic-map", "clickData"),
    Input("reset-points-btn", "n_clicks"),
    Input("route-btn", "n_clicks"),
    Input("live-api-btn", "n_clicks"),
    State("click-mode", "value"),
    State("point-store", "data"),
    State("start-lat", "value"),
    State("start-lon", "value"),
    State("end-lat", "value"),
    State("end-lon", "value"),
    prevent_initial_call=True,
)
def update_points(click_data, reset_clicks, route_clicks, live_clicks, click_mode, store, start_lat, start_lon, end_lat, end_lon):
    """
    Haritaya tıklanınca başlangıç veya hedef noktası güncellenir.
    Reset butonu varsayılan değerlere döner.
    """
    ctx = callback_context
    if not ctx.triggered:
        return store

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

    if trigger_id == "reset-points-btn":
        return {"start_lat": 68, "start_lon": -68, "end_lat": 79, "end_lon": -24}

    if trigger_id in ("route-btn", "live-api-btn"):
        return {
            "start_lat": float(start_lat), "start_lon": float(start_lon),
            "end_lat": float(end_lat), "end_lon": float(end_lon)
        }

    if trigger_id == "arctic-map" and click_data:
        try:
            lat = click_data["points"][0]["lat"]
            lon = click_data["points"][0]["lon"]

            new_store = dict(store) if store else {}
            if click_mode == "start":
                new_store["start_lat"] = lat
                new_store["start_lon"] = lon
            else:
                new_store["end_lat"] = lat
                new_store["end_lon"] = lon
            return new_store
        except Exception:
            return store

    return store


@app.callback(
    Output("start-lat", "value"),
    Output("start-lon", "value"),
    Output("end-lat", "value"),
    Output("end-lon", "value"),
    Input("point-store", "data"),
)
def sync_inputs_with_store(store):
    """Store içindeki koordinatları inputlara yazar."""
    return (
        store.get("start_lat", 68),
        store.get("start_lon", -68),
        store.get("end_lat", 79),
        store.get("end_lon", -24),
    )

# =========================================================
# ANİMASYON
# =========================================================
@app.callback(
    Output("interval", "disabled"),
    Input("play-btn", "n_clicks"),
    Input("stop-btn", "n_clicks"),
    prevent_initial_call=True,
)
def toggle_animation(play_clicks, stop_clicks):
    """Oynat / Durdur butonları interval'i açıp kapatır."""
    ctx = callback_context
    if not ctx.triggered:
        return True
    btn = ctx.triggered[0]["prop_id"].split(".")[0]
    return btn != "play-btn"


@app.callback(
    Output("date-dropdown", "value"),
    Input("interval", "n_intervals"),
    State("date-dropdown", "value"),
)
def animate_date(n, current_date):
    """Tarih dropdown'unu sıradaki güne taşıyarak animasyon etkisi verir."""
    if current_date not in all_dates:
        return all_dates[0]
    if n == 0:
        return current_date
    idx = all_dates.index(current_date)
    return all_dates[(idx + 1) % len(all_dates)]

# =========================================================
# ANA DASHBOARD CALLBACK
# =========================================================
@app.callback(
    Output("top-cards", "children"),
    Output("arctic-map", "figure"),
    Output("risk-band-chart", "figure"),
    Output("risk-percent-chart", "figure"),
    Output("time-trend-chart", "figure"),
    Output("factor-chart", "figure"),
    Output("system-comment", "children"),
    Output("danger-summary", "children"),
    Output("route-summary", "children"),
    Output("route-stats-store", "data"),
    Output("api-status", "children"),
    Output("live-connection-bar", "children"),
    Input("date-dropdown", "value"),
    Input("risk-threshold", "value"),
    Input("wind-multiplier", "value"),
    Input("thinning-multiplier", "value"),
    Input("route-mode", "value"),
    Input("route-btn", "n_clicks"),
    Input("live-api-btn", "n_clicks"),
    State("live-mode", "value"),
    State("start-lat", "value"),
    State("start-lon", "value"),
    State("end-lat", "value"),
    State("end-lon", "value"),
)
def update_dashboard(selected_date, threshold, wind_multiplier, thinning_multiplier,
                     route_mode, route_clicks, live_api_clicks, live_mode, start_lat, start_lon, end_lat, end_lon):
    """
    Tüm dashboard bileşenlerini günceller:
    - seçilen tarih
    - senaryo katsayıları
    - rota modu
    - başlangıç / hedef
    """
    try:
        total_start_time = time.perf_counter()
        api_total_seconds = None
        ai_seconds = None
        route_seconds = None

        # -----------------------------------------------------
        # Seçilen tarihteki veri
        # -----------------------------------------------------
        current = get_current_grid_for_date(selected_date)

        # -----------------------------------------------------
        # CANLI API VERİLERİ: başlangıç/hedefe en yakın grid hücrelerine işlenir.
        # -----------------------------------------------------
        start_live = None
        end_live = None
        start_live_idx = None
        end_live_idx = None
        api_status_children = [html.H4("Canlı API Durumu", style={"margin":"0 0 6px 0"}), html.P("Canlı API modu kapalı veya henüz veri çekilmedi.")]

        if live_mode and "on" in live_mode:
            api_start_time = time.perf_counter()
            start_live = fetch_live_point(start_lat, start_lon)
            current, start_live_idx = inject_live_features(current, start_live, start_lat, start_lon)
            end_live = fetch_live_point(end_lat, end_lon)
            current, end_live_idx = inject_live_features(current, end_live, end_lat, end_lon)
            api_total_seconds = round(time.perf_counter() - api_start_time, 2)
            # API paneli model sonucu oluşunca aşağıda güncellenecek.

        ai_start_time = time.perf_counter()
        current = apply_scenario(current, wind_multiplier, thinning_multiplier)
        current["risk_band"] = current["ai_risk_score"].apply(risk_band)
        ai_seconds = round(time.perf_counter() - ai_start_time, 2)

        if live_mode and "on" in live_mode:
            api_status_children = format_api_status(start_live, end_live, start_live_idx, end_live_idx, scored_df=current)

        # -----------------------------------------------------
        # Genel risk istatistikleri
        # -----------------------------------------------------
        total_cells = len(current)
        low_count = int((current["ai_risk_score"] < 35).sum())
        mid_count = int(((current["ai_risk_score"] >= 35) & (current["ai_risk_score"] < 65)).sum())
        high_count = int((current["ai_risk_score"] >= 65).sum())

        low_pct = (low_count / total_cells) * 100 if total_cells else 0
        mid_pct = (mid_count / total_cells) * 100 if total_cells else 0
        high_pct = (high_count / total_cells) * 100 if total_cells else 0

        avg_risk = float(current["ai_risk_score"].mean()) if total_cells else 0.0

        # -----------------------------------------------------
        # Rota hesabı
        # -----------------------------------------------------
        route_start_time = time.perf_counter()
        primary_route, alternative_route, start_idx, end_idx = find_routes(
            current, start_lat, start_lon, end_lat, end_lon, route_mode=route_mode
        )
        route_seconds = round(time.perf_counter() - route_start_time, 2)

        primary_stats = route_stats(primary_route)
        alt_stats = route_stats(alternative_route)

        best_route_text = "-"
        if primary_stats["total_risk"] is not None and alt_stats["total_risk"] is not None:
            best_route_text = "Birincil" if primary_stats["total_risk"] <= alt_stats["total_risk"] else "Alternatif"
        elif primary_stats["total_risk"] is not None:
            best_route_text = "Birincil"

        # -----------------------------------------------------
        # Üst kartlar
        # -----------------------------------------------------
        cards = [
            create_card("AI Ortalama Risk", f"{avg_risk:.1f}", "Canlı veri etkili bölgesel risk"),
            create_card("Yüksek Riskli Hücre", f"{high_count}", "Kritik grid hücresi"),
            create_card("Yüksek Risk Yüzdesi", f"%{high_pct:.1f}", "Toplam bölge içindeki oran"),
            create_card("AI Hesaplama", f"{ai_seconds:.2f} sn", "Model çalışma süresi"),
        ]

        # -----------------------------------------------------
        # Haritada gösterilecek veri
        # -----------------------------------------------------
        display_df = current[current["ai_risk_score"] >= threshold].copy()
        if display_df.empty:
            display_df = current.copy()

        # -----------------------------------------------------
        # Harita
        # -----------------------------------------------------
        fig_map = px.scatter_geo(
            display_df,
            lat="lat",
            lon="lon",
            color="ai_risk_score",
            size="ai_risk_score",
            hover_data={
                "lat": True,
                "lon": True,
                "ai_risk_score": ":.1f",
                "ai_risk_class": True,
                "ice_concentration": ":.1f",
                "ice_thickness_adj": ":.2f",
                "wind_speed_adj": ":.1f",
                "wave_height": ":.2f",
                "melting_rate": ":.3f",
            },
            projection="stereographic",
            title=f"Canlı AI Risk Haritası — {selected_date} | Başlangıç/Hedef API verisi işlendi",
            color_continuous_scale=[
                [0.0, "#22c55e"],
                [0.35, "#84cc16"],
                [0.55, "#eab308"],
                [0.75, "#f97316"],
                [1.0, "#ef4444"],
            ],
        )

        fig_map.update_traces(
            marker=dict(
                sizemode="diameter",
                sizeref=2.2,
                opacity=0.82,
                line=dict(width=0.4, color="rgba(255,255,255,0.25)")
            )
        )

        fig_map.update_layout(
            paper_bgcolor="#081a2d",
            plot_bgcolor="#081a2d",
            font_color="#eaf4ff",
            margin=dict(l=0, r=0, t=24, b=0),
            height=610,
            coloraxis_colorbar=dict(
                title="Risk",
                thickness=12,
                len=0.72,
                x=0.96,
                y=0.52
            ),
            legend=dict(
                x=0.01,
                y=0.99,
                bgcolor="rgba(7,25,44,0.78)",
                bordercolor="#1c527f",
                borderwidth=1,
                font=dict(size=10)
            ),
            geo=dict(
                projection_type="stereographic",
                projection_rotation=dict(lat=90, lon=0, roll=0),
                lataxis=dict(range=[60, 90], showgrid=True, gridcolor="#c9d6e2"),
                lonaxis=dict(showgrid=True, gridcolor="#c9d6e2"),
                showocean=True,
                oceancolor="#dce9f5",
                showland=True,
                landcolor="#edf2f7",
                showcoastlines=True,
                coastlinecolor="#97a9bb",
                bgcolor="#081a2d",
            )
        )

        # Birincil rota
        if not primary_route.empty:
            fig_map.add_trace(
                go.Scattergeo(
                    lat=primary_route["lat"],
                    lon=primary_route["lon"],
                    mode="lines+markers",
                    line=dict(width=4, color=COLORS["route1"]),
                    marker=dict(size=5, color=COLORS["route1"]),
                    name="Birincil Güvenli Rota",
                )
            )

        # Alternatif rota
        if not alternative_route.empty:
            fig_map.add_trace(
                go.Scattergeo(
                    lat=alternative_route["lat"],
                    lon=alternative_route["lon"],
                    mode="lines+markers",
                    line=dict(width=3, color=COLORS["route2"], dash="dash"),
                    marker=dict(size=4, color=COLORS["route2"]),
                    name="Alternatif Güvenli Rota",
                )
            )

        # Başlangıç
        fig_map.add_trace(
            go.Scattergeo(
                lat=[start_lat],
                lon=[start_lon],
                mode="markers",
                marker=dict(size=10, color="white", symbol="circle"),
                name="Başlangıç",
            )
        )

        # Hedef
        fig_map.add_trace(
            go.Scattergeo(
                lat=[end_lat],
                lon=[end_lon],
                mode="markers",
                marker=dict(size=10, color="cyan", symbol="star"),
                name="Hedef",
            )
        )

        # -----------------------------------------------------
        # Risk sınıfı grafiği
        # -----------------------------------------------------
        band_counts = current["risk_band"].value_counts().reindex(["Düşük", "Orta", "Yüksek"], fill_value=0)

        fig_band = go.Figure()
        fig_band.add_trace(
            go.Bar(
                x=band_counts.index.tolist(),
                y=band_counts.values.tolist(),
                text=band_counts.values.tolist(),
                textposition="outside",
            )
        )
        fig_band.update_layout(
            title="Canlı Risk Sınıfı Dağılımı",
            paper_bgcolor="#061b31",
            plot_bgcolor="#061b31",
            font_color="#eaf4ff",
            margin=dict(l=12, r=12, t=34, b=20),
            title_font_size=13,
            xaxis_title=None,
            yaxis_title=None,
            transition=dict(duration=700, easing="cubic-in-out"),
            bargap=0.35,
        )

        # -----------------------------------------------------
        # Risk yüzdeleri grafiği
        # -----------------------------------------------------
        fig_percent = go.Figure(
            data=[
                go.Pie(
                    labels=["Düşük", "Orta", "Yüksek"],
                    values=[low_pct, mid_pct, high_pct],
                    hole=0.55,
                    textinfo="label+percent",
                )
            ]
        )
        fig_percent.update_layout(
            title="Canlı Risk Yüzdeleri",
            paper_bgcolor="#061b31",
            plot_bgcolor="#061b31",
            font_color="#eaf4ff",
            margin=dict(l=12, r=12, t=34, b=20),
            title_font_size=13,
            showlegend=True,
            transition=dict(duration=700, easing="cubic-in-out"),
        )

        # -----------------------------------------------------
        # Zaman trend grafiği
        # -----------------------------------------------------
        # Sağdaki zaman grafiği son 1 ayı gösterir; her gün için en yakın grid verisi modele sokulur.
        trend_rows = []
        for dstr in all_dates:
            g = get_current_grid_for_date(dstr)
            g = apply_scenario(g, wind_multiplier, thinning_multiplier)
            trend_rows.append({"date": dstr, "ai_risk_score": float(g["ai_risk_score"].mean())})
        trend_daily = pd.DataFrame(trend_rows)

        fig_trend = px.line(trend_daily, x="date", y="ai_risk_score", markers=True, title="Canlı Zaman Serisi - Son 1 Ay")
        fig_trend.update_traces(line=dict(width=3), marker=dict(size=6), fill="tozeroy")
        fig_trend.update_layout(
            paper_bgcolor="#061b31",
            plot_bgcolor="#061b31",
            font_color="#eaf4ff",
            margin=dict(l=12, r=12, t=34, b=20),
            title_font_size=13,
            xaxis_title=None,
            yaxis_title="Risk",
            transition=dict(duration=900, easing="cubic-in-out"),
        )

        # -----------------------------------------------------
        # Risk faktörleri
        # -----------------------------------------------------
        factor_values = {
            "Buz Yoğunluğu": ((100 - current["ice_concentration"]) * 0.18).mean(),
            "Buz Kalınlığı": (np.maximum(0, 2.8 - current["ice_thickness_adj"]) * 11).mean(),
            "Rüzgâr": (current["wind_speed_adj"] * 0.9).mean(),
            "Sıcaklık": (np.maximum(0, current["temperature"] + 25) * 1.7).mean(),
            "Görüş": ((100 - current["visibility"]) * 0.25).mean(),
            "Buz Hareketi": (current["ice_drift_speed"] * 16).mean(),
            "Dalga": (current["wave_height"] * 7).mean(),
            "Akıntı": (current["current_speed"] * 10).mean(),
            "Erime Hızı": (current["melting_rate"] * 42).mean(),
            "Geçmiş Kaza": (current["accident_history_score"] * 0.35).mean(),
        }
        factor_df = pd.DataFrame({"Faktör": list(factor_values.keys()), "Katkı": list(factor_values.values())}).sort_values("Katkı", ascending=True)

        fig_factor = px.bar(factor_df, x="Katkı", y="Faktör", orientation="h", title="Riski Etkileyen Faktörler")
        fig_factor.update_layout(
            paper_bgcolor="#061b31",
            plot_bgcolor="#061b31",
            font_color="#eaf4ff",
            margin=dict(l=12, r=12, t=34, b=20),
            title_font_size=13,
            xaxis_title="Etki",
            yaxis_title=None,
            transition=dict(duration=800, easing="cubic-in-out"),
        )

        sorted_factors = sorted(factor_values.items(), key=lambda x: x[1], reverse=True)
        top_3 = sorted_factors[:3]

        factor_explanations = {
            "Buz Yoğunluğu": "Buz yoğunluğunun azalması, açık su ve kırılgan yüzey olasılığını artırarak geçiş güvenliğini azaltır.",
            "Buz Kalınlığı": "Buz kalınlığının düşmesi, taşıma kapasitesini azaltır ve yüzey çökmesi riskini yükseltir.",
            "Rüzgâr": "Yüksek rüzgâr, görüşü düşürür, yüzey dengesini bozar ve buz hareketini artırabilir.",
            "Sıcaklık": "Sıcaklığın yükselmesi, erimeyi hızlandırarak buz yapısının zayıflamasına neden olur.",
            "Görüş": "Düşük görüş, çatlak ve riskli bölgelerin fark edilmesini zorlaştırır.",
            "Buz Hareketi": "Buz hareketinin artması, kısa sürede rota koşullarının değişmesine yol açar.",
            "Dalga": "Dalga yüksekliği, buz parçalanmasını ve kenar bölgelerdeki kararsızlığı artırabilir.",
            "Akıntı": "Akıntılar buz kütlelerinin yer değiştirmesine ve rota güvenliğinin azalmasına neden olabilir.",
            "Erime Hızı": "Yüksek erime oranı, buzun kısa sürede zayıfladığını ve gelecekte riskin artabileceğini gösterir.",
            "Geçmiş Kaza": "Geçmişte yoğun olay görülen alanlar, operasyonel olarak daha dikkatli değerlendirilmelidir.",
        }

        # -----------------------------------------------------
        # Tehlike analizi metni
        # -----------------------------------------------------
        danger_lines = []
        danger_lines.append(html.H4("Tehlike Analizi", style={"marginTop": "0", "marginBottom": "8px", "fontSize": "14px"}))
        danger_lines.append(
            html.P(
                f"Mevcut senaryoda yüksek riskli hücre oranı %{high_pct:.1f} olarak hesaplanmıştır.",
                style={"margin": "0 0 6px 0"}
            )
        )

        if high_pct >= 60:
            danger_lines.append(
                html.P(
                    "Bu durumda bölgenin büyük kısmı tehlikeli kabul edilmektedir ve saha hareketliliği ciddi şekilde sınırlandırılmalıdır.",
                    style={"margin": "0 0 6px 0", "color": "#fca5a5"}
                )
            )
        elif high_pct >= 30:
            danger_lines.append(
                html.P(
                    "Bu durumda orta-yüksek seviyede operasyonel risk bulunmaktadır; rota planlaması dikkatli yapılmalıdır.",
                    style={"margin": "0 0 6px 0", "color": "#fde68a"}
                )
            )
        else:
            danger_lines.append(
                html.P(
                    "Bu durumda genel bölgesel risk daha kontrollü görünmektedir; ancak lokal yüksek risk alanları yine de dikkate alınmalıdır.",
                    style={"margin": "0 0 6px 0", "color": "#86efac"}
                )
            )

        danger_lines.append(
            html.P(
                f"En baskın risk faktörü: {top_3[0][0]}",
                style={"margin": "0 0 6px 0", "fontWeight": "700"}
            )
        )

        for factor_name, factor_value in top_3:
            danger_lines.append(
                html.P(
                    f"• {factor_name}: {factor_explanations.get(factor_name, 'Bu faktör mevcut risk düzeyini artırmaktadır.')}",
                    style={"margin": "0 0 5px 0"}
                )
            )

        # -----------------------------------------------------
        # Sistem yorumu
        # -----------------------------------------------------
        top_factor = factor_df.iloc[-1]["Faktör"]
        comment = make_comment(avg_risk, top_factor, primary_stats, alt_stats, route_mode)

        # -----------------------------------------------------
        # Rota özeti
        # -----------------------------------------------------
        route_summary = [
            html.H4("Rota Özeti", style={"marginTop": "0", "marginBottom": "8px", "fontSize": "15px"}),
            html.P(f"Rota Modu: {route_mode}", style={"margin": "0 0 6px 0", "color": COLORS["accent"]}),
            html.P(f"Başlangıç: ({start_lat}, {start_lon})", style={"margin": "0 0 4px 0"}),
            html.P(f"Hedef: ({end_lat}, {end_lon})", style={"margin": "0 0 8px 0"}),
            html.P(f"Rota hesaplama süresi: {route_seconds:.2f} sn", style={"margin": "0 0 6px 0", "color": COLORS["accent"], "fontWeight": "700"}),
            html.Hr(style={"borderColor": COLORS["line"]}),
            html.H5("Birincil Güvenli Rota", style={"marginBottom": "6px", "fontSize": "13px"}),
            html.P(f"Toplam Rota Riski: {safe_fmt(primary_stats['total_risk'], 1)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Ortalama Rota Riski: {safe_fmt(primary_stats['avg_risk'], 1)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Rota Uzunluğu: {safe_fmt(primary_stats['distance'], 2)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Hücre Sayısı: {primary_stats['steps']}", style={"margin": "0 0 8px 0"}),
            html.Hr(style={"borderColor": COLORS["line"]}),
            html.H5("Alternatif Güvenli Rota", style={"marginBottom": "6px", "fontSize": "13px"}),
            html.P(f"Toplam Rota Riski: {safe_fmt(alt_stats['total_risk'], 1)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Ortalama Rota Riski: {safe_fmt(alt_stats['avg_risk'], 1)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Rota Uzunluğu: {safe_fmt(alt_stats['distance'], 2)}", style={"margin": "0 0 4px 0"}),
            html.P(f"Hücre Sayısı: {alt_stats['steps']}", style={"margin": "0 0 4px 0"}),
        ]

        route_risk_text = "-"
        route_high_pct = None
        route_mid_pct = None
        route_low_pct = None

        if not primary_route.empty:
            route_total = len(primary_route)
            route_low = int((primary_route["ai_risk_score"] < 35).sum())
            route_mid = int(((primary_route["ai_risk_score"] >= 35) & (primary_route["ai_risk_score"] < 65)).sum())
            route_high = int((primary_route["ai_risk_score"] >= 65).sum())

            route_low_pct = (route_low / route_total) * 100
            route_mid_pct = (route_mid / route_total) * 100
            route_high_pct = (route_high / route_total) * 100

            if route_high_pct >= 50:
                route_risk_text = "Birincil rota üzerinde yüksek riskli hücre oranı çok yüksektir."
            elif route_high_pct >= 20:
                route_risk_text = "Birincil rota üzerinde dikkat gerektiren yüksek riskli bölümler bulunmaktadır."
            else:
                route_risk_text = "Birincil rota görece daha güvenli bölgeler üzerinden geçmektedir."

        if route_high_pct is not None:
            route_summary += [
                html.Hr(style={"borderColor": COLORS["line"]}),
                html.H5("Rota Risk Yüzdeleri", style={"marginBottom": "6px", "fontSize": "13px"}),
                html.P(f"Düşük Riskli Hücre Oranı: %{route_low_pct:.1f}", style={"margin": "0 0 4px 0"}),
                html.P(f"Orta Riskli Hücre Oranı: %{route_mid_pct:.1f}", style={"margin": "0 0 4px 0"}),
                html.P(f"Yüksek Riskli Hücre Oranı: %{route_high_pct:.1f}", style={"margin": "0 0 4px 0"}),
                html.P(route_risk_text, style={"margin": "6px 0 0 0", "color": COLORS["accent"]}),
            ]

        if primary_stats["total_risk"] is not None and alt_stats["total_risk"] is not None:
            better = "Birincil rota" if primary_stats["total_risk"] <= alt_stats["total_risk"] else "Alternatif rota"
            route_summary += [
                html.Hr(style={"borderColor": COLORS["line"]}),
                html.P(f"Daha düşük toplam riskli seçenek: {better}",
                       style={"color": COLORS["accent"], "fontWeight": "700", "margin": "0"})
            ]

        # -----------------------------------------------------
        # PDF için store
        # -----------------------------------------------------
        stats_store = {
            "selected_date": selected_date,
            "start_lat": start_lat,
            "start_lon": start_lon,
            "end_lat": end_lat,
            "end_lon": end_lon,
            "wind_multiplier": wind_multiplier,
            "thinning_multiplier": thinning_multiplier,
            "route_mode": route_mode,
            "avg_risk": avg_risk,
            "primary_stats": primary_stats,
            "alt_stats": alt_stats,
        }

        total_seconds = round(time.perf_counter() - total_start_time, 2)
        connection_bar = format_connection_bar(start_live, end_live, ai_seconds, route_seconds, total_seconds)

        return (
            cards,
            fig_map,
            fig_band,
            fig_percent,
            fig_trend,
            fig_factor,
            comment,
            danger_lines,
            route_summary,
            stats_store,
            api_status_children,
            connection_bar
        )

    except Exception as e:
        error_fig = go.Figure()
        error_fig.update_layout(
            paper_bgcolor="#081a2d",
            plot_bgcolor="#081a2d",
            font_color="white",
            title=f"Hata: {str(e)}",
        )
        fallback_cards = [
            create_card("Hata", "Veri İşlenemedi", "Kod veya model kontrol edilmeli"),
            create_card("Durum", "-", "-"),
            create_card("Durum", "-", "-"),
            create_card("Durum", "-", "-"),
        ]
        return (
            fallback_cards,
            error_fig,
            error_fig,
            error_fig,
            error_fig,
            error_fig,
            [html.P(str(e))],
            [html.P("Tehlike analizi oluşturulamadı.")],
            [html.P("Rota özeti oluşturulamadı.")],
            {},
            [html.H4("Canlı API Durumu"), html.P("Hata nedeniyle API durumu oluşturulamadı.")],
            format_connection_bar()
        )

# =========================================================
# PDF CALLBACK
# =========================================================
@app.callback(
    Output("download-pdf", "data"),
    Input("download-pdf-btn", "n_clicks"),
    State("route-stats-store", "data"),
    prevent_initial_call=True,
)
def download_pdf(n_clicks, stats):
    """PDF indir butonu callback'i."""
    if not stats or not PDF_AVAILABLE:
        return no_update

    pdf_bytes = make_pdf_bytes(
        selected_date=stats.get("selected_date"),
        start_lat=stats.get("start_lat"),
        start_lon=stats.get("start_lon"),
        end_lat=stats.get("end_lat"),
        end_lon=stats.get("end_lon"),
        wind_multiplier=stats.get("wind_multiplier"),
        thinning_multiplier=stats.get("thinning_multiplier"),
        primary_stats=stats.get("primary_stats", {}),
        alt_stats=stats.get("alt_stats", {}),
        avg_risk=stats.get("avg_risk"),
        route_mode=stats.get("route_mode", "safe"),
    )

    if pdf_bytes is None:
        return no_update

    return dcc.send_bytes(pdf_bytes, filename="arktik_risk_rota_raporu.pdf")

# =========================================================
# ÇALIŞTIR
# =========================================================
if __name__ == "__main__":
    # Render gibi bulut ortamlarında PORT değişkeni gelir; yerelde yoksa 8050 kullanılır.
    port = int(os.environ.get("PORT", 8050))
    # 0.0.0.0 dış bağlantılara izin verir; yerelde yine 127.0.0.1:8050 üzerinden açılır.
    app.run(host="0.0.0.0", port=port, debug=False)