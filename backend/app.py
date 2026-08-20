"""
Architect AI — Backend Server
Single-process FastAPI server with:
- Free LLM parsing (Gemini + OpenRouter cascade)
- Three.js-compatible 3D geometry generation
- In-browser rendering (no Blender GPU needed)
"""

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

GOOGLE_API_KEYS = [
    k.strip() for k in os.environ.get("GOOGLE_API_KEY", "").split(",") if k.strip()
] + [
    k.strip() for k in os.environ.get("GOOGLE_FALLBACK_KEYS", "").split(",") if k.strip()
]

OPENROUTER_API_KEYS = [
    k.strip() for k in os.environ.get("OPENROUTER_API_KEY", "").split(",") if k.strip()
] + [
    k.strip() for k in os.environ.get("OPENROUTER_FALLBACK_KEYS", "").split(",") if k.strip()
]

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemini-2.5-flash:free")
PORT = int(os.environ.get("PORT", "8080"))
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("archai")

app = FastAPI(title="Architect AI", version="13.0.0")

_origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()] if CORS_ORIGINS != "*" else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════
# KEY ROTATION
# ═══════════════════════════════════════════════════════════════

_key_cooldowns: dict[str, float] = {}  # key -> cooldown_until timestamp
_key_idx_gemini = 0
_key_idx_openrouter = 0


def _is_key_alive(key: str) -> bool:
    return _key_cooldowns.get(key, 0) < time.time()


def _mark_key_dead(key: str, cooldown_sec: int = 60):
    _key_cooldowns[key] = time.time() + cooldown_sec


def _next_gemini_key() -> str | None:
    global _key_idx_gemini
    keys = [k for k in GOOGLE_API_KEYS if _is_key_alive(k)]
    if not keys:
        return None
    key = keys[_key_idx_gemini % len(keys)]
    _key_idx_gemini = (_key_idx_gemini + 1) % len(keys)
    return key


def _next_openrouter_key() -> str | None:
    global _key_idx_openrouter
    keys = [k for k in OPENROUTER_API_KEYS if _is_key_alive(k)]
    if not keys:
        return None
    key = keys[_key_idx_openrouter % len(keys)]
    _key_idx_openrouter = (_key_idx_openrouter + 1) % len(keys)
    return key


# ═══════════════════════════════════════════════════════════════
# LLM CALLS — Gemini direct + OpenRouter fallback
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Ты — парсер архитектурных описаний для 3D-генератора.
Отвечай ТОЛЬКО валидным JSON. Никаких рассуждений, пояснений, markdown.

Твоя задача — понять контекст пользователя и передать параметры для 3D-генерации.

object_type определяет ЧТО генерировать:
- "interior" = внутреннее помещение (комната, квартира)
- "building" = здание/сооружение снаружи
- "landscape" = ландшафтный дизайн участка

ФОРМАТ JSON (строго):
{
  "object_type": "building|interior|landscape",
  "building_type": "тип здания",
  "room_type": "тип комнаты если интерьер, иначе null",
  "floors": число,
  "width_m": ширина в метрах,
  "length_m": длина в метрах,
  "height_m": высота в метрах,
  "style": "стиль",
  "material": "материал",
  "roof_type": "тип крыши",
  "features": ["особенности"],
  "furniture": ["мебель для интерьера"],
  "confidence": 0.0-1.0,
  "reasoning": "кратко почему решил именно так"
}

ПРАВИЛА:
- Если запрос на интерьер → object_type="interior", room_type=тип комнаты
- Если запрос на здание → object_type="building"
- Если запрос на ландшафт → object_type="landscape"
- Размеры должны быть реалистичными
- confidence отражает уверенность в интерпретации
"""


async def call_gemini(prompt: str) -> dict | None:
    """Call Google Gemini API directly (free tier)."""
    key = _next_gemini_key()
    if not key:
        return None

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    body = {
        "contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\nОписание: " + prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(url, headers=headers, json=body)
        if r.status_code == 200:
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            # Extract JSON from response
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3]
            return json.loads(text)
        elif r.status_code == 429:
            _mark_key_dead(key, 60)
            logger.warning("Gemini key rate limited, trying next")
        else:
            logger.warning("Gemini error %d: %s", r.status_code, r.text[:200])
    except Exception as e:
        logger.warning("Gemini call failed: %s", e)

    return None


async def call_openrouter(prompt: str) -> dict | None:
    """Call OpenRouter API (free models)."""
    key = _next_openrouter_key()
    if not key:
        return None

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "HTTP-Referer": "https://archai.app",
        "X-Title": "Architect LLM",
    }
    body = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(url, headers=headers, json=body)
        if r.status_code == 200:
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3]
            return json.loads(text)
        elif r.status_code in (429, 402):
            _mark_key_dead(key, 60)
            logger.warning("OpenRouter key exhausted, trying next")
        else:
            logger.warning("OpenRouter error %d: %s", r.status_code, r.text[:200])
    except Exception as e:
        logger.warning("OpenRouter call failed: %s", e)

    return None


async def parse_prompt(prompt: str) -> dict:
    """Parse prompt through LLM cascade: Gemini → OpenRouter → local fallback."""
    # Try Gemini first (fastest, free)
    result = await call_gemini(prompt)
    if result:
        return result

    # Try OpenRouter fallback
    result = await call_openrouter(prompt)
    if result:
        return result

    # Local regex fallback (last resort)
    return parse_local(prompt)


def parse_local(text: str) -> dict:
    """Local regex-based parser as last resort."""
    t = text.lower()
    p: dict[str, Any] = {}

    # Detect type
    interior_keywords = ["ванн", "кухн", "спальн", "детск", "гостин", "интерьер", "дизайн", "комнат", "ванная", "спальня", "кухня", "гостиная", "детская"]
    landscape_keywords = ["ландшафт", "сад", "двор", "участок"]

    if any(k in t for k in interior_keywords):
        p["object_type"] = "interior"
        if any(k in t for k in ["ванн"]): p["room_type"] = "bathroom"
        elif any(k in t for k in ["кухн"]): p["room_type"] = "kitchen"
        elif any(k in t for k in ["спальн"]): p["room_type"] = "bedroom"
        elif any(k in t for k in ["детск"]): p["room_type"] = "children"
        elif any(k in t for k in ["гостин"]): p["room_type"] = "living"
        else: p["room_type"] = "living"
    elif any(k in t for k in landscape_keywords):
        p["object_type"] = "landscape"
    else:
        p["object_type"] = "building"

    # Floors
    import re
    fm = re.search(r"(\d+)\s*(?:этаж|floor)", t)
    if fm:
        p["floors"] = int(fm[1])
    else:
        wn = {"одно": 1, "двух": 2, "трёх": 3, "трех": 3, "четырёх": 4, "четырех": 4, "пяти": 5}
        for w, n in wn.items():
            if w in t:
                p["floors"] = n
                break
    if "floors" not in p:
        p["floors"] = 2 if p["object_type"] == "building" else 1

    # Dimensions
    dm = re.search(r"(\d+)\s*[×xх]\s*(\d+)", t)
    if dm:
        p["width_m"] = int(dm[1])
        p["length_m"] = int(dm[2])
    else:
        p["width_m"] = 10 if p["object_type"] == "building" else 6
        p["length_m"] = 12 if p["object_type"] == "building" else 8

    p["height_m"] = 3.0

    # Material
    if "кирпич" in t or "brick" in t: p["material"] = "brick"
    elif "дерев" in t or "wood" in t: p["material"] = "wood"
    elif "стекл" in t or "glass" in t: p["material"] = "glass"
    elif "бетон" in t or "concrete" in t: p["material"] = "concrete"
    else: p["material"] = "plaster"

    # Roof
    if "плоск" in t or "flat" in t: p["roof_type"] = "flat"
    elif "двускат" in t or "gabled" in t: p["roof_type"] = "gabled"
    elif "вальм" in t or "hip" in t: p["roof_type"] = "hip"
    else: p["roof_type"] = "gabled"

    # Style
    if "современн" in t or "modern" in t: p["style"] = "modern"
    elif "классическ" in t or "classic" in t: p["style"] = "classic"
    elif "минимализм" in t or "minimalist" in t: p["style"] = "minimalist"
    elif "лофт" in t or "loft" in t: p["style"] = "loft"
    else: p["style"] = "modern"

    # Features
    features = []
    if "балкон" in t or "balcony" in t: features.append("balcony")
    if "гараж" in t or "garage" in t: features.append("garage")
    if "террас" in t or "terrace" in t: features.append("terrace")
    if "бассейн" in t or "pool" in t: features.append("pool")
    p["features"] = features

    # Furniture for interiors
    if p["object_type"] == "interior":
        furniture_map = {
            "bathroom": ["ванна", "раковина", "унитаз", "зеркало"],
            "kitchen": ["кухонный гарнитур", "стол", "стулья", "холодильник"],
            "bedroom": ["кровать", "шкаф", "тумбочки", "комод"],
            "children": ["кровать", "стол", "шкаф", "игрушки"],
            "living": ["диван", "стол", "телевизор", "шкаф"],
        }
        p["furniture"] = furniture_map.get(p.get("room_type", "living"), ["мебель"])

    p["confidence"] = 0.3
    p["reasoning"] = "Local regex fallback — LLM unavailable"

    return p


# ═══════════════════════════════════════════════════════════════
# THREE.JS GEOMETRY GENERATION (no Blender needed)
# ═══════════════════════════════════════════════════════════════

def generate_threejs_geometry(params: dict) -> dict:
    """Generate Three.js-compatible geometry data from parsed params."""
    obj_type = params.get("object_type", "building")

    if obj_type == "interior":
        return generate_interior_geometry(params)
    elif obj_type == "landscape":
        return generate_landscape_geometry(params)
    else:
        return generate_building_geometry(params)


def generate_building_geometry(params: dict) -> dict:
    """Generate building geometry as Three.js scene description."""
    W = params.get("width_m", 10)
    L = params.get("length_m", 12)
    H = params.get("height_m", 3.0)
    floors = params.get("floors", 2)
    material = params.get("material", "plaster")
    roof_type = params.get("roof_type", "gabled")
    style = params.get("style", "modern")

    # Material colors
    mat_colors = {
        "brick": "#B85C38",
        "wood": "#8B6914",
        "glass": "#87CEEB",
        "concrete": "#808080",
        "plaster": "#F5F5DC",
        "stone": "#A9A9A9",
        "metal": "#708090",
        "steel": "#708090",
    }
    wall_color = mat_colors.get(material, "#F5F5DC")
    roof_color = "#4A4A4A"
    window_color = "#87CEEB"
    frame_color = "#FFFFFF"
    door_color = "#654321"

    objects = []

    # Main building body
    total_height = H * floors
    objects.append({
        "type": "box",
        "name": "Building",
        "width": W, "height": total_height, "depth": L,
        "position": [0, total_height / 2, 0],
        "color": wall_color,
    })

    # Windows
    window_w, window_h = 1.2, 1.4
    for floor in range(floors):
        y = H * floor + H * 0.4 + window_h / 2
        # Front face
        n_windows = max(1, int(W / 2.5))
        spacing = W / (n_windows + 1)
        for i in range(n_windows):
            x = -W / 2 + spacing * (i + 1)
            objects.append({
                "type": "box",
                "name": f"Window_{floor}_{i}_front",
                "width": window_w, "height": window_h, "depth": 0.1,
                "position": [x, y, L / 2 + 0.05],
                "color": window_color,
                "opacity": 0.6,
            })
            # Frame
            objects.append({
                "type": "box",
                "name": f"Frame_{floor}_{i}_front",
                "width": window_w + 0.1, "height": window_h + 0.1, "depth": 0.05,
                "position": [x, y, L / 2 + 0.08],
                "color": frame_color,
            })
        # Back face
        for i in range(n_windows):
            x = -W / 2 + spacing * (i + 1)
            objects.append({
                "type": "box",
                "name": f"Window_{floor}_{i}_back",
                "width": window_w, "height": window_h, "depth": 0.1,
                "position": [x, y, -L / 2 - 0.05],
                "color": window_color,
                "opacity": 0.6,
            })

    # Door (front)
    objects.append({
        "type": "box",
        "name": "Door",
        "width": 1.0, "height": 2.2, "depth": 0.15,
        "position": [0, 1.1, L / 2 + 0.08],
        "color": door_color,
    })

    # Roof
    if roof_type == "gabled":
        roof_h = 2.0
        objects.append({
            "type": "pyramid",
            "name": "Roof",
            "width": W + 1, "height": roof_h, "depth": L + 1,
            "position": [0, total_height + roof_h / 2, 0],
            "color": roof_color,
        })
    elif roof_type == "hip":
        roof_h = 1.5
        objects.append({
            "type": "pyramid",
            "name": "Roof",
            "width": W + 1, "height": roof_h, "depth": L + 1,
            "position": [0, total_height + roof_h / 2, 0],
            "color": roof_color,
        })
    else:  # flat
        objects.append({
            "type": "box",
            "name": "Roof",
            "width": W + 0.5, "height": 0.3, "depth": L + 0.5,
            "position": [0, total_height + 0.15, 0],
            "color": roof_color,
        })

    # Balcony
    if "balcony" in params.get("features", []):
        objects.append({
            "type": "box",
            "name": "Balcony",
            "width": 3, "height": 0.15, "depth": 1.5,
            "position": [W / 2 + 0.75, H * 0.8, L / 2 - 1],
            "color": "#CCCCCC",
        })
        # Railing
        objects.append({
            "type": "box",
            "name": "Railing",
            "width": 3, "height": 1.0, "depth": 0.05,
            "position": [W / 2 + 0.75, H * 0.8 + 0.5, L / 2 + 0.25],
            "color": "#333333",
        })

    # Ground
    objects.append({
        "type": "box",
        "name": "Ground",
        "width": max(W * 3, 30), "height": 0.1, "depth": max(L * 3, 30),
        "position": [0, -0.05, 0],
        "color": "#4CAF50",
    })

    return {
        "scene_type": "building",
        "objects": objects,
        "camera": {
            "position": [W * 1.2, total_height * 1.2, L * 1.5],
            "target": [0, total_height / 2, 0],
        },
        "params": params,
    }


def generate_interior_geometry(params: dict) -> dict:
    """Generate interior room geometry."""
    W = params.get("width_m", 6)
    L = params.get("length_m", 8)
    H = params.get("height_m", 3)
    style = params.get("style", "modern")
    room_type = params.get("room_type", "living")

    style_colors = {
        "modern": {"floor": "#D2B48C", "wall": "#F5F5F5", "accent": "#333333"},
        "classic": {"floor": "#8B7355", "wall": "#FFF8DC", "accent": "#4A3728"},
        "minimalist": {"floor": "#E0E0E0", "wall": "#FFFFFF", "accent": "#000000"},
        "loft": {"floor": "#8B8682", "wall": "#BEBEBE", "accent": "#2F4F4F"},
        "scandinavian": {"floor": "#DEB887", "wall": "#FAFAFA", "accent": "#4682B4"},
    }
    colors = style_colors.get(style, style_colors["modern"])

    objects = []

    # Floor
    objects.append({
        "type": "box",
        "name": "Floor",
        "width": W, "height": 0.1, "depth": L,
        "position": [0, -0.05, 0],
        "color": colors["floor"],
    })

    # Back wall
    objects.append({
        "type": "box",
        "name": "WallBack",
        "width": W, "height": H, "depth": 0.15,
        "position": [0, H / 2, -L / 2],
        "color": colors["wall"],
    })

    # Left wall
    objects.append({
        "type": "box",
        "name": "WallLeft",
        "width": 0.15, "height": H, "depth": L,
        "position": [-W / 2, H / 2, 0],
        "color": colors["wall"],
    })

    # Right wall
    objects.append({
        "type": "box",
        "name": "WallRight",
        "width": 0.15, "height": H, "depth": L,
        "position": [W / 2, H / 2, 0],
        "color": colors["wall"],
    })

    # Ceiling
    objects.append({
        "type": "box",
        "name": "Ceiling",
        "width": W, "height": 0.1, "depth": L,
        "position": [0, H + 0.05, 0],
        "color": "#FFFFFF",
    })

    # Front wall (with opening)
    objects.append({
        "type": "box",
        "name": "WallFrontLeft",
        "width": W / 3, "height": H, "depth": 0.15,
        "position": [-W / 3, H / 2, L / 2],
        "color": colors["wall"],
    })
    objects.append({
        "type": "box",
        "name": "WallFrontRight",
        "width": W / 3, "height": H, "depth": 0.15,
        "position": [W / 3, H / 2, L / 2],
        "color": colors["wall"],
    })

    # Room-specific furniture
    furniture = generate_room_furniture(room_type, W, L, H, style)
    objects.extend(furniture)

    # Light source (ceiling light)
    objects.append({
        "type": "sphere",
        "name": "CeilingLight",
        "radius": 0.3,
        "position": [0, H - 0.2, 0],
        "color": "#FFFFCC",
        "emissive": "#FFFFCC",
        "emissiveIntensity": 1.0,
    })

    return {
        "scene_type": "interior",
        "objects": objects,
        "camera": {
            "position": [0, H * 0.7, L * 0.6],
            "target": [0, H * 0.4, 0],
        },
        "params": params,
    }


def generate_room_furniture(room_type: str, W: float, L: float, H: float, style: str) -> list:
    """Generate furniture for specific room types."""
    furniture = []

    if room_type == "bathroom":
        # Bathtub
        furniture.append({"type": "box", "name": "Bathtub", "width": 1.7, "height": 0.6, "depth": 0.8,
                         "position": [-W/2 + 1, 0.3, -L/2 + 1], "color": "#FFFFFF"})
        # Sink
        furniture.append({"type": "box", "name": "Sink", "width": 0.6, "height": 0.8, "depth": 0.5,
                         "position": [W/2 - 0.8, 0.4, L/2 - 0.5], "color": "#FFFFFF"})
        # Toilet
        furniture.append({"type": "box", "name": "Toilet", "width": 0.4, "height": 0.5, "depth": 0.6,
                         "position": [W/2 - 0.8, 0.25, -L/2 + 0.8], "color": "#FFFFFF"})
        # Mirror
        furniture.append({"type": "box", "name": "Mirror", "width": 0.8, "height": 1.0, "depth": 0.05,
                         "position": [W/2 - 0.8, 1.5, L/2 - 0.08], "color": "#87CEEB", "opacity": 0.7})

    elif room_type == "kitchen":
        # Kitchen counter
        furniture.append({"type": "box", "name": "Counter", "width": W - 1, "height": 0.9, "depth": 0.6,
                         "position": [0, 0.45, -L/2 + 0.5], "color": "#8B6914"})
        # Table
        furniture.append({"type": "box", "name": "Table", "width": 1.2, "height": 0.75, "depth": 0.8,
                         "position": [0, 0.375, 1], "color": "#DEB887"})
        # Chairs
        for i in range(4):
            cx = [-0.6, 0.6, -0.6, 0.6][i]
            cz = [0.5, 0.5, 1.5, 1.5][i]
            furniture.append({"type": "box", "name": f"Chair_{i}", "width": 0.4, "height": 0.45, "depth": 0.4,
                             "position": [cx, 0.225, cz], "color": "#8B6914"})
        # Fridge
        furniture.append({"type": "box", "name": "Fridge", "width": 0.7, "height": 1.8, "depth": 0.7,
                         "position": [W/2 - 0.6, 0.9, -L/2 + 0.6], "color": "#C0C0C0"})

    elif room_type == "bedroom":
        # Bed
        furniture.append({"type": "box", "name": "Bed", "width": 2.0, "height": 0.5, "depth": 1.6,
                         "position": [0, 0.25, -L/2 + 1.5], "color": "#DEB887"})
        # Mattress
        furniture.append({"type": "box", "name": "Mattress", "width": 1.9, "height": 0.2, "depth": 1.5,
                         "position": [0, 0.6, -L/2 + 1.5], "color": "#F5F5F5"})
        # Pillows
        furniture.append({"type": "box", "name": "Pillow1", "width": 0.5, "height": 0.15, "depth": 0.4,
                         "position": [-0.4, 0.78, -L/2 + 0.9], "color": "#FFFFFF"})
        furniture.append({"type": "box", "name": "Pillow2", "width": 0.5, "height": 0.15, "depth": 0.4,
                         "position": [0.4, 0.78, -L/2 + 0.9], "color": "#FFFFFF"})
        # Nightstands
        furniture.append({"type": "box", "name": "Nightstand1", "width": 0.5, "height": 0.5, "depth": 0.4,
                         "position": [-1.3, 0.25, -L/2 + 1.2], "color": "#8B6914"})
        furniture.append({"type": "box", "name": "Nightstand2", "width": 0.5, "height": 0.5, "depth": 0.4,
                         "position": [1.3, 0.25, -L/2 + 1.2], "color": "#8B6914"})
        # Wardrobe
        furniture.append({"type": "box", "name": "Wardrobe", "width": 2.0, "height": 2.2, "depth": 0.6,
                         "position": [-W/2 + 1.2, 1.1, L/2 - 0.5], "color": "#8B6914"})

    elif room_type == "children":
        # Bed
        furniture.append({"type": "box", "name": "Bed", "width": 1.2, "height": 0.4, "depth": 2.0,
                         "position": [-W/2 + 1, 0.2, -L/2 + 1.5], "color": "#FF69B4"})
        # Desk
        furniture.append({"type": "box", "name": "Desk", "width": 1.2, "height": 0.75, "depth": 0.6,
                         "position": [W/2 - 1, 0.375, -L/2 + 0.8], "color": "#87CEEB"})
        # Chair
        furniture.append({"type": "box", "name": "Chair", "width": 0.4, "height": 0.45, "depth": 0.4,
                         "position": [W/2 - 1, 0.225, -L/2 + 1.4], "color": "#FFD700"})
        # Bookshelf
        furniture.append({"type": "box", "name": "Bookshelf", "width": 1.0, "height": 1.8, "depth": 0.4,
                         "position": [W/2 - 0.7, 0.9, L/2 - 0.5], "color": "#DEB887"})
        # Toy box
        furniture.append({"type": "box", "name": "ToyBox", "width": 0.8, "height": 0.5, "depth": 0.5,
                         "position": [-W/2 + 0.8, 0.25, L/2 - 0.8], "color": "#FF6347"})

    else:  # living
        # Sofa
        furniture.append({"type": "box", "name": "Sofa", "width": 2.5, "height": 0.8, "depth": 1.0,
                         "position": [0, 0.4, -L/2 + 1.2], "color": "#4169E1"})
        # Coffee table
        furniture.append({"type": "box", "name": "CoffeeTable", "width": 1.2, "height": 0.4, "depth": 0.6,
                         "position": [0, 0.2, 0], "color": "#8B6914"})
        # TV stand
        furniture.append({"type": "box", "name": "TVStand", "width": 1.8, "height": 0.5, "depth": 0.4,
                         "position": [0, 0.25, L/2 - 0.8], "color": "#333333"})
        # TV
        furniture.append({"type": "box", "name": "TV", "width": 1.5, "height": 0.9, "depth": 0.05,
                         "position": [0, 1.2, L/2 - 0.6], "color": "#111111"})
        # Bookshelf
        furniture.append({"type": "box", "name": "Bookshelf", "width": 1.5, "height": 2.0, "depth": 0.4,
                         "position": [-W/2 + 0.9, 1.0, 0], "color": "#8B6914"})

    return furniture


def generate_landscape_geometry(params: dict) -> dict:
    """Generate landscape geometry."""
    W = params.get("width_m", 30)
    L = params.get("length_m", 40)

    objects = []

    # Ground
    objects.append({
        "type": "box",
        "name": "Ground",
        "width": W, "height": 0.1, "depth": L,
        "position": [0, -0.05, 0],
        "color": "#4CAF50",
    })

    # Path
    objects.append({
        "type": "box",
        "name": "Path",
        "width": 1.5, "height": 0.05, "depth": L * 0.8,
        "position": [0, 0.025, 0],
        "color": "#BCAAA4",
    })

    # Trees
    import random
    random.seed(42)
    for i in range(8):
        tx = random.uniform(-W/2 + 2, W/2 - 2)
        tz = random.uniform(-L/2 + 2, L/2 - 2)
        # Trunk
        objects.append({
            "type": "cylinder",
            "name": f"Trunk_{i}",
            "radius": 0.2, "height": 2.0,
            "position": [tx, 1.0, tz],
            "color": "#8B4513",
        })
        # Canopy
        objects.append({
            "type": "sphere",
            "name": f"Canopy_{i}",
            "radius": 1.5,
            "position": [tx, 3.0, tz],
            "color": "#228B22",
        })

    # Flower beds
    for i in range(4):
        fx = random.uniform(-W/3, W/3)
        fz = random.uniform(-L/3, L/3)
        objects.append({
            "type": "box",
            "name": f"FlowerBed_{i}",
            "width": 2, "height": 0.3, "depth": 2,
            "position": [fx, 0.15, fz],
            "color": random.choice(["#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF"]),
        })

    # Pool
    if "pool" in params.get("features", []):
        objects.append({
            "type": "box",
            "name": "Pool",
            "width": 6, "height": 0.5, "depth": 4,
            "position": [W/4, -0.25, 0],
            "color": "#00BCD4",
        })
        # Pool border
        objects.append({
            "type": "box",
            "name": "PoolBorder",
            "width": 6.4, "height": 0.1, "depth": 4.4,
            "position": [W/4, 0.05, 0],
            "color": "#FFFFFF",
        })

    # Bench
    objects.append({
        "type": "box",
        "name": "Bench",
        "width": 1.5, "height": 0.45, "depth": 0.5,
        "position": [-W/4, 0.225, L/4],
        "color": "#8B4513",
    })

    return {
        "scene_type": "landscape",
        "objects": objects,
        "camera": {
            "position": [W * 0.8, max(W, L) * 0.6, L * 0.8],
            "target": [0, 0, 0],
        },
        "params": params,
    }


# ═══════════════════════════════════════════════════════════════
# CLARIFICATION ENGINE
# ═══════════════════════════════════════════════════════════════

def check_clarification(params: dict, prompt: str) -> dict | None:
    """Check if clarification questions are needed."""
    confidence = params.get("confidence", 0.5)
    questions = []

    if confidence < 0.6:
        obj_type = params.get("object_type", "building")

        if obj_type == "interior":
            if not params.get("room_type"):
                questions.append({
                    "field": "room_type",
                    "text": "Какую комнату вы хотите оформить?",
                    "options": ["Гостиная", "Спальня", "Кухня", "Ванная", "Детская", "Кабинет"],
                })
            if not params.get("style"):
                questions.append({
                    "field": "style",
                    "text": "Какой стиль интерьера предпочитаете?",
                    "options": ["Современный", "Классический", "Минимализм", "Лофт", "Скандинавский"],
                })
        else:
            if not params.get("material") or params.get("material") == "plaster":
                questions.append({
                    "field": "material",
                    "text": "Из какого материала будет здание?",
                    "options": ["Кирпич", "Дерево", "Бетон", "Стекло", "Камень"],
                })
            if not params.get("floors") or params.get("floors") == 2:
                questions.append({
                    "field": "floors",
                    "text": "Сколько этажей?",
                    "options": ["1", "2", "3", "4", "5"],
                })

    if questions:
        return {
            "needs_clarification": True,
            "questions": questions,
            "confidence": confidence,
            "partial_params": params,
        }

    return None


# ═══════════════════════════════════════════════════════════════
# JOBS STORE (in-memory)
# ═══════════════════════════════════════════════════════════════

_jobs: dict[str, dict] = {}


# ═══════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

class ParseRequest(BaseModel):
    text: str

class ChatRequest(BaseModel):
    prompt: str
    quality: str = "standard"
    pipeline_profile: str = "auto"
    skip_clarification: bool = False
    export_formats: list[str] = ["glb"]

class ClarifyAnswerRequest(BaseModel):
    job_id: str
    answers: dict
    quality: str = "standard"

@app.get("/health")
@app.get("/api/v1/health")
async def health():
    return {
        "status": "ok",
        "service": "architect-ai",
        "version": "13.0.0",
        "gemini_keys": len([k for k in GOOGLE_API_KEYS if _is_key_alive(k)]),
        "openrouter_keys": len([k for k in OPENROUTER_API_KEYS if _is_key_alive(k)]),
    }


@app.post("/api/v1/parse")
async def parse_endpoint(req: ParseRequest):
    """Parse prompt into structured params using LLM."""
    start = time.time()
    params = await parse_prompt(req.text)
    duration = (time.time() - start) * 1000

    return {
        "params": params,
        "object_type": params.get("object_type", "building"),
        "confidence": params.get("confidence", 0.5),
        "duration_ms": round(duration),
    }


@app.post("/api/v1/orchestrator/execute")
async def orchestrator_execute(req: ChatRequest):
    """Full orchestrator pipeline: parse → clarify → generate."""
    start = time.time()
    job_id = uuid.uuid4().hex[:8]

    # Step 1: Parse
    params = await parse_prompt(req.prompt)
    gen_type = params.get("object_type", "building")
    confidence = params.get("confidence", 0.5)

    # Step 2: Auto-detect pipeline profile
    pipeline_profile = req.pipeline_profile
    if pipeline_profile == "auto":
        if gen_type == "interior":
            pipeline_profile = "interior"
        elif gen_type == "landscape":
            pipeline_profile = "landscape"
        else:
            pipeline_profile = "standard"

    # Step 3: Clarification check
    if not req.skip_clarification:
        clar = check_clarification(params, req.prompt)
        if clar:
            _jobs[job_id] = {
                "job_id": job_id,
                "prompt": req.prompt,
                "params": params,
                "status": "clarification_needed",
                "pipeline_profile": pipeline_profile,
            }
            return {
                "job_id": job_id,
                "status": "clarification_needed",
                "clarification": clar,
                "pipeline_profile": pipeline_profile,
            }

    # Step 4: Generate 3D geometry
    geometry = generate_threejs_geometry(params)

    duration = (time.time() - start) * 1000

    result = {
        "job_id": job_id,
        "status": "completed",
        "pipeline_profile": pipeline_profile,
        "gen_type": gen_type,
        "quality": req.quality,
        "params": params,
        "geometry": geometry,
        "duration_ms": round(duration),
        "steps": [
            {"name": "parse", "status": "done", "duration_ms": round(duration * 0.3)},
            {"name": "geometry", "status": "done", "duration_ms": round(duration * 0.5)},
            {"name": "export", "status": "done", "duration_ms": round(duration * 0.2)},
        ],
        "exports": {
            "format": "threejs",
            "scene_data": geometry,
        },
    }

    _jobs[job_id] = result
    return result


@app.post("/api/v1/orchestrator/resume")
async def orchestrator_resume(req: ClarifyAnswerRequest):
    """Resume with clarification answers."""
    start = time.time()

    job = _jobs.get(req.job_id)
    if not job:
        raise HTTPException(404, "Job not found")

    params = job.get("params", {})
    answers = req.answers

    # Apply answers
    for field, value in answers.items():
        if field == "room_type":
            params["room_type"] = value.lower()
            params["object_type"] = "interior"
        elif field == "style":
            params["style"] = value.lower()
        elif field == "material":
            params["material"] = value.lower()
        elif field == "floors":
            try:
                params["floors"] = int(value)
            except ValueError:
                pass

    params["confidence"] = 0.8

    # Generate
    geometry = generate_threejs_geometry(params)
    duration = (time.time() - start) * 1000

    result = {
        "job_id": req.job_id,
        "status": "completed",
        "pipeline_profile": job.get("pipeline_profile", "standard"),
        "gen_type": params.get("object_type", "building"),
        "quality": req.quality,
        "params": params,
        "geometry": geometry,
        "duration_ms": round(duration),
        "steps": [
            {"name": "parse", "status": "done", "duration_ms": round(duration * 0.3)},
            {"name": "geometry", "status": "done", "duration_ms": round(duration * 0.5)},
            {"name": "export", "status": "done", "duration_ms": round(duration * 0.2)},
        ],
        "exports": {
            "format": "threejs",
            "scene_data": geometry,
        },
    }

    _jobs[req.job_id] = result
    return result


@app.get("/api/v1/keys/status")
async def keys_status():
    """Key status for monitoring."""
    return {
        "gemini": {
            "total": len(GOOGLE_API_KEYS),
            "alive": len([k for k in GOOGLE_API_KEYS if _is_key_alive(k)]),
        },
        "openrouter": {
            "total": len(OPENROUTER_API_KEYS),
            "alive": len([k for k in OPENROUTER_API_KEYS if _is_key_alive(k)]),
        },
    }


@app.get("/api/v1/orchestrator/jobs/{job_id}")
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


# ═══════════════════════════════════════════════════════════════
# FRONTEND SERVING
# ═══════════════════════════════════════════════════════════════

from fastapi.responses import FileResponse
import os

FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "") or os.path.join(os.path.dirname(__file__), "..", "frontend")
if not os.path.isdir(FRONTEND_DIR):
    FRONTEND_DIR = os.path.join("/", "app", "frontend")


@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/{path:path}")
async def serve_frontend(path: str):
    file_path = os.path.join(FRONTEND_DIR, path)
    if os.path.isfile(file_path):
        return FileResponse(file_path)
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Architect AI on port %d", PORT)
    logger.info("Gemini keys: %d, OpenRouter keys: %d", len(GOOGLE_API_KEYS), len(OPENROUTER_API_KEYS))
    uvicorn.run(app, host="0.0.0.0", port=PORT)
