"""
Disaster Tweet Analyzer Streamlit application.

This file intentionally avoids any numpy compatibility shim. NumPy 1.26.x
already handles the relevant import paths, and mutating sys.modules before
torch loads can crash the process.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model_artifacts"

st.set_page_config(
    page_title="Disaster Tweet Analyzer",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Page background ── */
.stApp {
    background: linear-gradient(160deg, #f0f4ff 0%, #f8faff 50%, #eef2ff 100%);
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #0c1445 0%, #1a237e 45%, #283593 100%);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    color: white;
    margin-bottom: 1.75rem;
    box-shadow: 0 20px 60px rgba(12, 20, 69, 0.25);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(255,255,255,0.06) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -80px; left: 30%;
    width: 320px; height: 320px;
    background: radial-gradient(circle, rgba(100,180,255,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    margin: 0 0 0.5rem 0;
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.hero p {
    margin: 0;
    color: #c5cae9;
    font-size: 1rem;
    max-width: 60rem;
    line-height: 1.6;
}
.hero-chips {
    display: flex;
    gap: 0.6rem;
    margin-top: 1.2rem;
    flex-wrap: wrap;
}
.hero-chip {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    font-size: 0.78rem;
    color: #e8eaf6;
    font-weight: 500;
}

/* ── Panels ── */
.panel {
    background: white;
    border: 1px solid #e8ecff;
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 4px 20px rgba(26, 35, 126, 0.06);
}

/* ── Metric cards ── */
.metric-card {
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    min-height: 128px;
    color: white;
    box-shadow: 0 8px 24px rgba(0,0,0,0.14);
    position: relative;
    overflow: hidden;
}
.metric-card::after {
    content: '';
    position: absolute;
    top: -20px; right: -20px;
    width: 100px; height: 100px;
    background: rgba(255,255,255,0.08);
    border-radius: 50%;
}
.metric-card h3 {
    margin: 0 0 0.5rem 0;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-weight: 600;
    opacity: 0.85;
}
.metric-card .value {
    font-size: 1.35rem;
    font-weight: 800;
    margin: 0 0 0.3rem 0;
    line-height: 1.2;
}
.metric-card .sub {
    font-size: 0.84rem;
    opacity: 0.8;
    margin: 0;
}
.metric-danger  { background: linear-gradient(135deg, #c62828 0%, #b71c1c 100%); }
.metric-safe    { background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%); }
.metric-info    { background: linear-gradient(135deg, #1565c0 0%, #0d47a1 100%); }
.metric-warning { background: linear-gradient(135deg, #e65100 0%, #bf360c 100%); }

/* ── Risk badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}
.badge-critical { background: #fce4ec; color: #880e4f; }
.badge-high     { background: #fbe9e7; color: #bf360c; }
.badge-medium   { background: #fff8e1; color: #e65100; }
.badge-low      { background: #e8f5e9; color: #1b5e20; }

/* ── Tweet quote card ── */
.tweet-card {
    background: white;
    border-left: 4px solid #3f51b5;
    border-radius: 0 14px 14px 0;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(63, 81, 181, 0.08);
    font-size: 1rem;
    line-height: 1.65;
    color: #1e293b;
}
.tweet-card .tweet-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #3f51b5;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

/* ── Actionable alert ── */
.alert-critical {
    background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
    border: 1px solid #fecdd3;
    border-left: 4px solid #ef4444;
    border-radius: 0 14px 14px 0;
    padding: 1rem 1.25rem;
    color: #7f1d1d;
    font-weight: 600;
    font-size: 0.92rem;
    margin-top: 0.75rem;
}

/* ── Map container ── */
.map-section {
    background: white;
    border-radius: 16px;
    padding: 1.25rem 1.4rem 1.4rem 1.4rem;
    box-shadow: 0 4px 20px rgba(26, 35, 126, 0.06);
    border: 1px solid #e8ecff;
    margin-top: 1.25rem;
}
.map-section h4 {
    margin: 0 0 0.75rem 0;
    font-size: 1rem;
    font-weight: 700;
    color: #1a237e;
}
.map-legend {
    display: flex;
    gap: 1.25rem;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
    font-size: 0.82rem;
    color: #475569;
    font-weight: 500;
}
.legend-dot {
    display: inline-block;
    width: 10px; height: 10px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
}

/* ── Location chips ── */
.location-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.75rem;
}
.location-chip {
    background: #eef2ff;
    color: #3730a3;
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid #c7d2fe;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: white;
    border-right: 1px solid #e8ecff;
}
.sidebar-status {
    background: #f0f4ff;
    border: 1px solid #c7d2fe;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.88rem;
    line-height: 1.5;
}
.sidebar-status .status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    vertical-align: middle;
}
.dot-green  { background: #22c55e; }
.dot-yellow { background: #f59e0b; }
.dot-blue   { background: #3b82f6; }

/* ── Footer ── */
.footer {
    color: #94a3b8;
    text-align: center;
    padding: 1.25rem 0 0.5rem 0;
    margin-top: 2.5rem;
    border-top: 1px solid #e8ecff;
    font-size: 0.82rem;
}
</style>
"""


@dataclass
class ModelConfig:
    model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    max_length: int = 128
    hidden_sizes: Tuple[int, ...] = (384, 128, 64)
    dropout_rate: float = 0.4
    disaster_threshold: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.hidden_sizes, list):
            self.hidden_sizes = tuple(self.hidden_sizes)


class EnhancedRoBERTaClassifier(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        from transformers import AutoModel

        self.roberta = AutoModel.from_pretrained(config.model_name)
        self.classifier = nn.Sequential(
            nn.Dropout(config.dropout_rate),
            nn.Linear(768, config.hidden_sizes[0]),
            nn.BatchNorm1d(config.hidden_sizes[0]),
            nn.GELU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_sizes[0], config.hidden_sizes[1]),
            nn.BatchNorm1d(config.hidden_sizes[1]),
            nn.GELU(),
            nn.Linear(config.hidden_sizes[1], config.hidden_sizes[2]),
            nn.BatchNorm1d(config.hidden_sizes[2]),
            nn.ReLU(),
            nn.Linear(config.hidden_sizes[2], 1),
            nn.Sigmoid(),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(outputs.last_hidden_state[:, 0])


class TextPreprocessor:
    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        data = data or {}
        self.disaster_keywords = frozenset(data.get("disaster_keywords", [
            "fire", "flood", "earthquake", "hurricane", "tornado", "explosion",
            "crash", "accident", "emergency", "evacuation", "storm", "tsunami",
            "cyclone", "landslide", "wildfire", "bombing", "shooting", "attack",
            "collapse", "eruption", "avalanche", "drought", "famine", "disaster",
            "catastrophe", "devastation", "destruction", "casualties", "victims",
            "rescue", "relief", "damage", "destroyed", "killed", "injured",
            "trapped", "missing", "dead", "death", "outbreak", "pandemic",
        ]))
        self.metaphor_indicators = frozenset(data.get("metaphor_indicators", [
            "like", "as", "than", "feels", "feels like", "office", "mental",
            "politics", "workout", "gym", "exercise", "training", "work",
            "hit harder than", "worse than", "like a", "as bad as", "killing it",
            "on fire", "crushing it", "slaying", "destroyed the competition",
        ]))
        self.positive_context = frozenset(data.get("positive_context", [
            "beautiful", "amazing", "great", "love", "awesome", "wonderful",
            "vacation", "holiday", "trip", "travel", "beach", "sunset", "fun",
            "enjoy", "happy", "excited", "relaxing", "peaceful", "delicious",
            "perfect", "concert", "movie", "music", "song", "album", "track",
        ]))
        self.safe_hashtags = frozenset(data.get("safe_hashtags", [
            "#travel", "#vacation", "#worklife", "#mentalhealth", "#selfcare",
            "#gymlife", "#fitness", "#workout", "#food", "#coffee", "#beach",
            "#sunset", "#photography", "#music", "#vibes", "#mood",
        ]))
        self.safe_phrases = data.get("safe_phrases", [
            "just got back", "can't wait to go back", "mental health day",
            "office politics", "workout", "gym session", "leg day",
            "quads are on fire", "crushed my", "hit the gym", "pure fire",
            "watched", "movie", "book", "reading", "listening to", "good vibes",
            "great food", "amazing views", "perfect weather", "had fun",
            "great time", "love this place", "traffic is", "on repeat",
            "binge watching", "killing this workout", "lit", "absolute fire",
        ])

    @staticmethod
    def clean_text(text: str) -> str:
        if text is None or (isinstance(text, float) and np.isnan(text)):
            return ""
        value = str(text).lower()
        value = re.sub(r"http\S+|www\S+|https\S+", "", value, flags=re.MULTILINE)
        value = re.sub(r"<.*?>", "", value)
        value = re.sub(r"[^\w\s@#]", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    def analyze_context(self, text: str) -> Dict[str, bool]:
        lowered = str(text).lower()
        return {
            "has_disaster_keyword": any(word in lowered for word in self.disaster_keywords),
            "has_metaphor": any(word in lowered for word in self.metaphor_indicators),
            "has_positive_context": any(word in lowered for word in self.positive_context),
            "has_safe_hashtag": any(tag in lowered for tag in self.safe_hashtags),
            "has_safe_phrase": any(phrase in lowered for phrase in self.safe_phrases),
            "has_fire_reference": "fire" in lowered and any(
                token in lowered for token in ("pure", "absolute", "song", "track", "album")
            ),
        }


class LocationExtractor:
    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        data = data or {}
        self.gazetteer = frozenset(data.get("gazetteer", [
            "chennai", "madras", "bhubaneswar", "kolkata", "calcutta", "mumbai",
            "bombay", "delhi", "new delhi", "bangalore", "bengaluru", "hyderabad",
            "pune", "ahmedabad", "surat", "goa", "kerala", "dhaka",
            "new york", "london", "paris", "tokyo", "sydney", "toronto", "berlin",
            "los angeles", "chicago", "houston", "seattle", "miami", "california",
        ]))
        self.city_coords = data.get("city_coords", {
            "chennai": {"lat": 13.08, "lng": 80.27, "country": "India"},
            "mumbai": {"lat": 19.08, "lng": 72.88, "country": "India"},
            "delhi": {"lat": 28.70, "lng": 77.10, "country": "India"},
            "bangalore": {"lat": 12.97, "lng": 77.59, "country": "India"},
            "kolkata": {"lat": 22.57, "lng": 88.36, "country": "India"},
            "hyderabad": {"lat": 17.39, "lng": 78.49, "country": "India"},
            "goa": {"lat": 15.30, "lng": 74.12, "country": "India"},
            "dhaka": {"lat": 23.73, "lng": 90.39, "country": "Bangladesh"},
            "new york": {"lat": 40.71, "lng": -74.01, "country": "United States"},
            "los angeles": {"lat": 34.05, "lng": -118.24, "country": "United States"},
            "tokyo": {"lat": 35.68, "lng": 139.65, "country": "Japan"},
            "london": {"lat": 51.51, "lng": -0.13, "country": "United Kingdom"},
            "houston": {"lat": 29.76, "lng": -95.37, "country": "United States"},
            "seattle": {"lat": 47.61, "lng": -122.33, "country": "United States"},
        })
        self.nlp = self._load_spacy_pipeline()

    @staticmethod
    def _load_spacy_pipeline() -> Any:
        try:
            import spacy
            return spacy.load("en_core_web_sm")
        except Exception:
            return None

    def extract_spacy(self, text: str) -> List[str]:
        if self.nlp is None:
            return []
        try:
            doc = self.nlp(text)
            return [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")]
        except Exception:
            return []

    def extract_fuzzy(self, text: str, threshold: int = 85) -> List[str]:
        try:
            from fuzzywuzzy import fuzz
        except ImportError:
            return []
        matches: List[str] = []
        for token in text.split():
            cleaned = token.strip('.,!?;:"()[]{}#@').lower()
            for location in self.gazetteer:
                if fuzz.ratio(cleaned, location) >= threshold:
                    matches.append(location.title())
                    break
        return sorted(set(matches))

    def get_coordinates(self, location: str) -> Optional[Dict[str, Any]]:
        coords = self.city_coords.get(location.lower())
        if not coords:
            return None
        return {
            "city": location.title(),
            "country": coords["country"],
            "latitude": coords["lat"],
            "longitude": coords["lng"],
        }

    def extract_all(self, text: str) -> Dict[str, Any]:
        locations: set[str] = set()
        methods: List[str] = []
        found = self.extract_spacy(text)
        if found:
            locations.update(found)
            methods.append("spaCy NER")
        fuzzy = self.extract_fuzzy(text)
        if fuzzy:
            locations.update(fuzzy)
            methods.append("Fuzzy matching")
        coordinates = [c for c in (self.get_coordinates(loc) for loc in locations) if c]
        return {"locations": sorted(locations), "methods": methods, "coordinates": coordinates}


@st.cache_resource(show_spinner="Loading AI artifacts...")
def load_artifacts() -> Dict[str, Any]:
    """Module-level cached loader with explicit return state."""
    artifacts: Dict[str, Any] = {
        "model": None,
        "tokenizer": None,
        "config": ModelConfig(),
        "preprocessor": TextPreprocessor(),
        "location_extractor": LocationExtractor(),
        "is_loaded": False,
        "load_error": None,
    }
    model_path = MODEL_DIR / "disaster_classifier.pt"
    tokenizer_path = MODEL_DIR / "tokenizer"
    preprocessor_path = MODEL_DIR / "preprocessor.json"
    location_path = MODEL_DIR / "location_data.json"

    if preprocessor_path.exists():
        try:
            with preprocessor_path.open(encoding="utf-8") as handle:
                artifacts["preprocessor"] = TextPreprocessor(json.load(handle))
        except Exception as exc:
            artifacts["load_error"] = f"Preprocessor load failed: {exc}"

    if location_path.exists():
        try:
            with location_path.open(encoding="utf-8") as handle:
                artifacts["location_extractor"] = LocationExtractor(json.load(handle))
        except Exception as exc:
            artifacts["load_error"] = f"Location data load failed: {exc}"

    if not model_path.exists():
        return artifacts

    try:
        from transformers import AutoTokenizer
        checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=False)
        saved = checkpoint.get("config", {})
        valid_keys = set(inspect.signature(ModelConfig.__init__).parameters) - {"self"}
        config = ModelConfig(**{key: value for key, value in saved.items() if key in valid_keys})
        model = EnhancedRoBERTaClassifier(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        tokenizer = (
            AutoTokenizer.from_pretrained(str(tokenizer_path))
            if tokenizer_path.exists()
            else AutoTokenizer.from_pretrained(config.model_name)
        )
        artifacts.update({
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
            "is_loaded": True,
            "load_error": None,
        })
    except Exception as exc:
        artifacts["load_error"] = f"Model load failed: {exc}"

    return artifacts


class DisasterTweetAnalyzer:
    def __init__(self, artifacts: Dict[str, Any]) -> None:
        self.model = artifacts["model"]
        self.tokenizer = artifacts["tokenizer"]
        self.config: ModelConfig = artifacts["config"]
        self.preprocessor: TextPreprocessor = artifacts["preprocessor"]
        self.location_extractor: LocationExtractor = artifacts["location_extractor"]
        self.is_loaded: bool = artifacts["is_loaded"]
        self.load_error: Optional[str] = artifacts["load_error"]

    def predict_disaster(self, text: str) -> Tuple[bool, float]:
        context = self.preprocessor.analyze_context(text)
        if context["has_safe_phrase"] or context["has_fire_reference"]:
            if not (context["has_disaster_keyword"] and not context["has_metaphor"]):
                return False, 0.1
        if self.model is None or self.tokenizer is None:
            return self._keyword_predict(context)
        encoding = self.tokenizer(
            TextPreprocessor.clean_text(text),
            truncation=True,
            padding="max_length",
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            probability = self.model(encoding["input_ids"], encoding["attention_mask"]).item()
        if context["has_metaphor"] and not context["has_disaster_keyword"]:
            probability *= 0.3
        if context["has_positive_context"]:
            probability *= 0.5
        if context["has_safe_hashtag"]:
            probability *= 0.4
        return probability > self.config.disaster_threshold, probability

    @staticmethod
    def _keyword_predict(context: Dict[str, bool]) -> Tuple[bool, float]:
        if not context["has_disaster_keyword"]:
            return False, 0.1
        score = 0.8
        if context["has_metaphor"]:
            score -= 0.5
        if context["has_positive_context"]:
            score -= 0.4
        if context["has_safe_hashtag"]:
            score -= 0.3
        score = max(0.1, score)
        return score > 0.5, score

    def analyze(self, text: str) -> Dict[str, Any]:
        is_disaster, confidence = self.predict_disaster(text)
        location_info = self.location_extractor.extract_all(text)
        risk_score = confidence * 0.7 + (0.3 if location_info["locations"] else 0.0)
        if risk_score >= 0.8:
            risk_level = "CRITICAL"
        elif risk_score >= 0.6:
            risk_level = "HIGH"
        elif risk_score >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        return {
            "text": text,
            "is_disaster": is_disaster,
            "confidence": confidence,
            "locations": location_info["locations"],
            "coordinates": location_info["coordinates"],
            "methods": location_info["methods"],
            "risk_level": risk_level,
            "risk_score": risk_score,
            "actionable": is_disaster and bool(location_info["locations"]),
        }


# ──────────────────────────────────────────────
#  Map helpers
# ──────────────────────────────────────────────

_RISK_RGBA: Dict[str, List[int]] = {
    "CRITICAL": [198, 40, 40, 220],
    "HIGH":     [230, 81, 0,  220],
    "MEDIUM":   [245, 158, 11, 220],
    "LOW":      [46, 125, 50, 200],
}
_DISASTER_RGBA = [198, 40, 40, 220]   # red
_SAFE_RGBA     = [46, 125, 50, 200]   # green
_NEUTRAL_RGBA  = [63, 81, 181, 210]   # indigo

_CARTO_POSITRON = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


def _scatter_layer(data: List[Dict], color: List[int], radius: int = 45_000) -> pdk.Layer:
    return pdk.Layer(
        "ScatterplotLayer",
        data=data,
        get_position=["lon", "lat"],
        get_fill_color=color,
        get_line_color=[255, 255, 255, 200],
        get_radius=radius,
        stroked=True,
        line_width_min_pixels=2,
        pickable=True,
        auto_highlight=True,
    )


def _text_layer(data: List[Dict]) -> pdk.Layer:
    return pdk.Layer(
        "TextLayer",
        data=data,
        get_position=["lon", "lat"],
        get_text="city",
        get_size=13,
        get_color=[15, 23, 42, 220],
        get_background_color=[255, 255, 255, 210],
        background=True,
        get_pixel_offset=[0, 54],
        pickable=False,
    )


_MAP_TOOLTIP = {
    "html": (
        "<div style='font-family:Inter,sans-serif;line-height:1.5;'>"
        "<b style='font-size:13px;'>{city}</b><br/>"
        "<span style='color:#94a3b8;font-size:11px;'>{country}</span><br/>"
        "<span style='color:#cbd5e1;font-size:11px;'>📍 {coords}</span>"
        "</div>"
    ),
    "style": {
        "backgroundColor": "#0f172a",
        "color": "white",
        "borderRadius": "10px",
        "padding": "10px 14px",
        "boxShadow": "0 8px 24px rgba(0,0,0,0.3)",
    },
}


def render_location_map(
    coordinates: List[Dict[str, Any]],
    risk_level: str = "HIGH",
    height: int = 430,
    title: str = "Detected Location",
) -> None:
    """Interactive pydeck map for a single tweet result."""
    if not coordinates:
        st.markdown(
            "<div class='panel' style='text-align:center;color:#94a3b8;padding:2rem 1rem;'>"
            "No mappable locations were detected in this tweet.</div>",
            unsafe_allow_html=True,
        )
        return

    color = _RISK_RGBA.get(risk_level, _NEUTRAL_RGBA)
    data = [
        {
            "lat": c["latitude"],
            "lon": c["longitude"],
            "city": c["city"],
            "country": c["country"],
            "coords": f"{c['latitude']:.4f}, {c['longitude']:.4f}",
        }
        for c in coordinates
    ]

    avg_lat = sum(d["lat"] for d in data) / len(data)
    avg_lon = sum(d["lon"] for d in data) / len(data)
    zoom = 3 if len(data) > 3 else (4 if len(data) > 1 else 6)

    deck = pdk.Deck(
        layers=[_scatter_layer(data, color), _text_layer(data)],
        initial_view_state=pdk.ViewState(latitude=avg_lat, longitude=avg_lon, zoom=zoom, pitch=0),
        tooltip=_MAP_TOOLTIP,
        map_style=_CARTO_POSITRON,
    )

    st.markdown(f"<div class='map-section'><h4>📍 {title}</h4>", unsafe_allow_html=True)
    st.pydeck_chart(deck, use_container_width=True, height=height)

    chips_html = "<div class='location-chips'>"
    for d in data:
        chips_html += (
            f"<span class='location-chip'>"
            f"{d['city']}, {d['country']} &nbsp;·&nbsp; {d['coords']}"
            f"</span>"
        )
    chips_html += "</div></div>"
    st.markdown(chips_html, unsafe_allow_html=True)


def render_batch_map(batch_coords: List[Dict[str, Any]], height: int = 460) -> None:
    """Multi-color pydeck map for batch results (red = disaster, green = safe)."""
    if not batch_coords:
        return

    disaster_pts = [d for d in batch_coords if d.get("is_disaster")]
    safe_pts     = [d for d in batch_coords if not d.get("is_disaster")]

    layers: List[pdk.Layer] = []
    if disaster_pts:
        layers += [_scatter_layer(disaster_pts, _DISASTER_RGBA, 55_000), _text_layer(disaster_pts)]
    if safe_pts:
        layers += [_scatter_layer(safe_pts, _SAFE_RGBA, 42_000), _text_layer(safe_pts)]

    avg_lat = sum(d["lat"] for d in batch_coords) / len(batch_coords)
    avg_lon = sum(d["lon"] for d in batch_coords) / len(batch_coords)
    zoom = 2 if len(batch_coords) > 5 else 4

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=avg_lat, longitude=avg_lon, zoom=zoom, pitch=0),
        tooltip=_MAP_TOOLTIP,
        map_style=_CARTO_POSITRON,
    )

    st.markdown(
        "<div class='map-section'>"
        "<h4>🗺️ All Detected Locations</h4>"
        "<div class='map-legend'>"
        "<span><span class='legend-dot' style='background:#c62828;'></span>Disaster tweet</span>"
        "<span><span class='legend-dot' style='background:#2e7d32;'></span>Non-disaster tweet</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.pydeck_chart(deck, use_container_width=True, height=height)
    st.markdown("</div>", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────

def render_sidebar(analyzer: DisasterTweetAnalyzer) -> None:
    with st.sidebar:
        st.markdown("## 🚨 Disaster Analyzer")
        st.markdown("---")

        if analyzer.is_loaded:
            st.markdown(
                "<div class='sidebar-status'>"
                "<span class='status-dot dot-green'></span>"
                "<b>Trained model active</b><br/>"
                "<span style='color:#475569;font-size:0.82rem;'>RoBERTa + custom classifier</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        elif analyzer.load_error:
            st.markdown(
                "<div class='sidebar-status'>"
                "<span class='status-dot dot-yellow'></span>"
                "<b>Fallback mode</b><br/>"
                f"<span style='color:#475569;font-size:0.82rem;'>{analyzer.load_error[:90]}</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='sidebar-status'>"
                "<span class='status-dot dot-blue'></span>"
                "<b>Keyword fallback</b><br/>"
                "<span style='color:#475569;font-size:0.82rem;'>No checkpoint found</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("### Capabilities")
        for cap in [
            "🔍 Disaster / non-disaster classification",
            "📍 Location extraction (spaCy + fuzzy)",
            "🗺️ Interactive map with risk coloring",
            "📊 Composite urgency scoring",
            "📁 Batch CSV analysis with export",
        ]:
            st.markdown(
                f"<div style='font-size:0.86rem;margin-bottom:0.4rem;color:#334155;'>{cap}</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### Risk levels")
        for level, desc in [
            ("CRITICAL", "≥ 80% composite score"),
            ("HIGH",     "≥ 60%"),
            ("MEDIUM",   "≥ 40%"),
            ("LOW",      "< 40%"),
        ]:
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:0.5rem;"
                f"margin-bottom:0.35rem;font-size:0.84rem;'>"
                f"<span class='badge badge-{level.lower()}'>{level}</span>"
                f"<span style='color:#64748b;'>{desc}</span></div>",
                unsafe_allow_html=True,
            )


# ──────────────────────────────────────────────
#  Single tweet analysis
# ──────────────────────────────────────────────

def render_single_analysis(analyzer: DisasterTweetAnalyzer) -> None:
    st.markdown("### Analyze a Tweet")

    text = st.text_area(
        "Tweet text",
        height=110,
        placeholder="e.g. Flood warning issued for Houston area. Residents advised to evacuate immediately.",
    )

    c1, c2, _ = st.columns([1, 1, 5])
    with c1:
        analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)
    with c2:
        clear_clicked = st.button("Clear", use_container_width=True)

    if clear_clicked:
        st.rerun()
    if not analyze_clicked:
        return
    if not text.strip():
        st.warning("Please enter a tweet before running analysis.")
        return

    with st.spinner("Running inference…"):
        result = analyzer.analyze(text)

    st.markdown("---")

    # Tweet quote card
    st.markdown(
        f"<div class='tweet-card'>"
        f"<div class='tweet-label'>Input tweet</div>"
        f"{result['text']}"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Metric cards
    col1, col2, col3 = st.columns(3)

    with col1:
        variant = "metric-danger" if result["is_disaster"] else "metric-safe"
        label   = "Disaster Detected" if result["is_disaster"] else "No Disaster"
        conf    = f"{result['confidence']:.1%}" if result["is_disaster"] else f"{1 - result['confidence']:.1%}"
        st.markdown(
            f"<div class='metric-card {variant}'>"
            f"<h3>Classification</h3>"
            f"<p class='value'>{label}</p>"
            f"<p class='sub'>{conf} confidence</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col2:
        badge_cls = f"badge-{result['risk_level'].lower()}"
        st.markdown(
            f"<div class='panel' style='min-height:128px;'>"
            f"<h4 style='margin:0 0 0.6rem 0;font-size:0.75rem;text-transform:uppercase;"
            f"letter-spacing:0.1em;color:#64748b;font-weight:600;'>Risk Level</h4>"
            f"<span class='badge {badge_cls}'>{result['risk_level']}</span>"
            f"<p style='margin-top:0.7rem;font-size:1.05rem;font-weight:700;color:#1e293b;'>"
            f"{result['risk_score']:.1%} composite score</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col3:
        if result["locations"]:
            locs_html = "".join(
                f"<span class='location-chip'>{loc.title()}</span>"
                for loc in result["locations"]
            )
            method_text = ", ".join(result["methods"])
            st.markdown(
                f"<div class='panel' style='min-height:128px;'>"
                f"<h4 style='margin:0 0 0.6rem 0;font-size:0.75rem;text-transform:uppercase;"
                f"letter-spacing:0.1em;color:#64748b;font-weight:600;'>Locations Detected</h4>"
                f"<div class='location-chips'>{locs_html}</div>"
                f"<p style='margin-top:0.55rem;font-size:0.78rem;color:#94a3b8;'>{method_text}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='panel' style='min-height:128px;'>"
                "<h4 style='margin:0 0 0.6rem 0;font-size:0.75rem;text-transform:uppercase;"
                "letter-spacing:0.1em;color:#64748b;font-weight:600;'>Locations Detected</h4>"
                "<p style='color:#94a3b8;margin:0;'>No known locations found in this tweet.</p>"
                "</div>",
                unsafe_allow_html=True,
            )

    # Actionable alert
    if result["actionable"]:
        st.markdown(
            "<div class='alert-critical'>"
            "⚠️ <b>Actionable Alert</b> — Disaster language and a recognized geographic location "
            "were both detected. This tweet may require emergency response attention."
            "</div>",
            unsafe_allow_html=True,
        )

    # Map
    render_location_map(
        result["coordinates"],
        risk_level=result["risk_level"],
        height=440,
        title=f"Location Map — {result['risk_level']} Risk",
    )


# ──────────────────────────────────────────────
#  Batch analysis
# ──────────────────────────────────────────────

def render_batch_results(results: List[Dict[str, Any]]) -> None:
    total      = len(results)
    disasters  = sum(1 for r in results if r["is_disaster"])
    with_loc   = sum(1 for r in results if r["locations"])
    actionable = sum(1 for r in results if r["actionable"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"<div class='metric-card metric-info'><h3>Total Tweets</h3>"
            f"<p class='value'>{total}</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"<div class='metric-card metric-danger'><h3>Disasters</h3>"
            f"<p class='value'>{disasters}</p>"
            f"<p class='sub'>{disasters/total:.0%} of total</p></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"<div class='metric-card metric-warning'><h3>With Location</h3>"
            f"<p class='value'>{with_loc}</p></div>",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"<div class='metric-card metric-safe'><h3>Actionable</h3>"
            f"<p class='value'>{actionable}</p>"
            f"<p class='sub'>disaster + location</p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    frame = pd.DataFrame([{
        "Tweet": (r["text"][:67] + "…") if len(r["text"]) > 70 else r["text"],
        "Disaster": "Yes" if r["is_disaster"] else "No",
        "Confidence": f"{r['confidence']:.1%}",
        "Locations": ", ".join(r["locations"]) if r["locations"] else "—",
        "Risk": r["risk_level"],
    } for r in results])
    st.dataframe(frame, use_container_width=True, height=260)

    # Build colored batch map data
    batch_coords: List[Dict[str, Any]] = [
        {
            "lat": coord["latitude"],
            "lon": coord["longitude"],
            "city": coord["city"],
            "country": coord["country"],
            "coords": f"{coord['latitude']:.4f}, {coord['longitude']:.4f}",
            "is_disaster": item["is_disaster"],
        }
        for item in results
        for coord in item["coordinates"]
    ]
    if batch_coords:
        render_batch_map(batch_coords)


def run_batch_analysis(tweets: List[str], analyzer: DisasterTweetAnalyzer) -> List[Dict[str, Any]]:
    progress = st.progress(0.0)
    results: List[Dict[str, Any]] = []
    for index, tweet in enumerate(tweets, start=1):
        results.append(analyzer.analyze(tweet))
        progress.progress(index / len(tweets))
    return results


def render_batch_analysis(analyzer: DisasterTweetAnalyzer) -> None:
    st.markdown("### Batch Analysis")
    method = st.radio("Input method", ["Paste text", "Upload CSV"], horizontal=True)

    if method == "Paste text":
        raw_input = st.text_area("Tweets, one per line", height=200, placeholder="Tweet 1\nTweet 2\nTweet 3")
        if st.button("Analyze Batch", type="primary"):
            tweets = [line.strip() for line in raw_input.splitlines() if line.strip()]
            if not tweets:
                st.warning("Enter at least one tweet.")
                return
            render_batch_results(run_batch_analysis(tweets, analyzer))
        return

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is None:
        return
    frame = pd.read_csv(uploaded_file)
    st.dataframe(frame.head(), use_container_width=True)
    text_column = st.selectbox("Select the text column", frame.columns)
    if st.button("Analyze CSV", type="primary"):
        tweets = [str(v) for v in frame[text_column].fillna("")]
        results = run_batch_analysis(tweets, analyzer)
        output = frame.copy()
        output["is_disaster"] = [r["is_disaster"] for r in results]
        output["confidence"]  = [r["confidence"]  for r in results]
        output["locations"]   = [", ".join(r["locations"]) for r in results]
        output["risk_level"]  = [r["risk_level"]  for r in results]
        render_batch_results(results)
        st.download_button(
            "⬇️ Download Results CSV",
            output.to_csv(index=False),
            "analysis_results.csv",
            "text/csv",
        )


# ──────────────────────────────────────────────
#  Test cases
# ──────────────────────────────────────────────

def render_test_cases(analyzer: DisasterTweetAnalyzer) -> None:
    st.markdown("### Quick Test Cases")
    test_groups = [
        ("Expected positives — disaster tweets", [
            "Massive earthquake hits Tokyo, buildings collapsing everywhere.",
            "Emergency evacuation in Chennai due to cyclone approach.",
            "Building collapse in Mumbai after explosion. Multiple casualties reported.",
            "Flood warning issued for Houston area. Residents advised to evacuate.",
            "Wildfire spreading rapidly near Los Angeles. Emergency services responding.",
        ]),
        ("Expected negatives — non-disaster tweets", [
            "This new track by Arijit is pure fire. Been on repeat all day.",
            "Office politics hit harder than any real storm. Mental health day please.",
            "Totally crushed my leg day workout. My quads are on fire. #GymLife",
            "Had a fantastic time in Kerala. The backwaters are a dream.",
            "Just arrived in Bangalore for a tech conference.",
            "Great coffee shop in Seattle with amazing views.",
        ]),
    ]
    for title, cases in test_groups:
        st.markdown(f"#### {title}")
        for case in cases:
            with st.expander(case):
                result = analyzer.analyze(case)
                c1, c2, c3 = st.columns(3)
                with c1:
                    if result["is_disaster"]:
                        st.error(f"Disaster · {result['confidence']:.1%} confidence")
                    else:
                        st.success(f"Not disaster · {1 - result['confidence']:.1%} confidence")
                with c2:
                    locs = ", ".join(result["locations"]) if result["locations"] else "No location"
                    st.info(f"📍 {locs}")
                with c3:
                    badge_cls = f"badge-{result['risk_level'].lower()}"
                    st.markdown(
                        f"<span class='badge {badge_cls}'>{result['risk_level']}</span>"
                        f" <span style='color:#64748b;font-size:0.86rem;'>"
                        f"{result['risk_score']:.1%}</span>",
                        unsafe_allow_html=True,
                    )
                if result["coordinates"]:
                    render_location_map(
                        result["coordinates"],
                        risk_level=result["risk_level"],
                        height=320,
                        title="Location",
                    )


# ──────────────────────────────────────────────
#  Performance
# ──────────────────────────────────────────────

def render_performance(analyzer: DisasterTweetAnalyzer) -> None:
    st.markdown("### Model Performance")
    if analyzer.is_loaded:
        try:
            checkpoint = torch.load(
                str(MODEL_DIR / "disaster_classifier.pt"),
                map_location="cpu",
                weights_only=False,
            )
            metrics = checkpoint.get("metrics", {})
            c1, c2, c3, c4, c5 = st.columns(5)
            for col, label, key, fmt in [
                (c1, "Accuracy",  "accuracy",  ".2%"),
                (c2, "Precision", "precision", ".2%"),
                (c3, "Recall",    "recall",    ".2%"),
                (c4, "F1 Score",  "f1",        ".2%"),
                (c5, "MCC",       "mcc",       ".3f"),
            ]:
                col.metric(label, f"{metrics.get(key, 0):{fmt}}")
            history = checkpoint.get("training_history", [])
            if history:
                history_frame = pd.DataFrame(history)
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### Loss curve")
                    st.line_chart(history_frame[["train_loss", "val_loss"]])
                with col2:
                    st.markdown("#### Accuracy curve")
                    st.line_chart(history_frame[["train_acc", "val_acc"]])
        except Exception:
            st.info("Performance metrics were not available in the saved checkpoint.")
    else:
        st.info("The trained checkpoint is not loaded — only fallback keyword analysis is available.")

    st.markdown("---")
    st.markdown("#### Model architecture")
    st.code(
        "RoBERTa base encoder  (cardiffnlp/twitter-roberta-base-sentiment-latest)\n"
        "  → CLS token pooling\n"
        "  → Dropout(0.4) + Linear(768→384) + BatchNorm + GELU\n"
        "  → Dropout(0.4) + Linear(384→128) + BatchNorm + GELU\n"
        "  →               Linear(128→64)  + BatchNorm + ReLU\n"
        "  →               Linear(64→1)   + Sigmoid\n"
        "  → Disaster probability",
        language="text",
    )


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────

def main() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
            <h1>🚨 Disaster Tweet Analyzer</h1>
            <p>
                Real-time disaster classification using a fine-tuned RoBERTa model,
                combined with NLP-powered location extraction and interactive map visualization.
            </p>
            <div class="hero-chips">
                <span class="hero-chip">RoBERTa · Twitter fine-tuned</span>
                <span class="hero-chip">spaCy NER + Fuzzy matching</span>
                <span class="hero-chip">Interactive pydeck maps</span>
                <span class="hero-chip">Batch CSV analysis</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    analyzer = DisasterTweetAnalyzer(load_artifacts())
    render_sidebar(analyzer)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Analyze Tweet",
        "📁 Batch Analysis",
        "🧪 Test Cases",
        "📈 Performance",
    ])
    with tab1:
        render_single_analysis(analyzer)
    with tab2:
        render_batch_analysis(analyzer)
    with tab3:
        render_test_cases(analyzer)
    with tab4:
        render_performance(analyzer)

    st.markdown(
        "<div class='footer'>"
        "Disaster Tweet Analyzer &nbsp;·&nbsp; Streamlit + PyTorch + pydeck"
        "&nbsp;·&nbsp; RoBERTa base encoder with custom classifier head"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
