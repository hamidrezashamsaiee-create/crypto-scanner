"""ارتباط با OpenRouter: تبدیل متن یا عکس چارت به «دستور اسکن»."""
import base64
import io
import json
import os
import re

import requests
import streamlit as st
from PIL import Image, ImageOps

from engine import FIELDS, OPS, PATTERN_LABELS, PATTERNS

TIMEFRAMES = ("1d", "4h", "1h")
DEFAULT_MODEL = "google/gemini-2.5-flash"


def _secret(name, default=""):
    try:
        return st.secrets.get(name, default) or default
    except Exception:  # noqa: BLE001
        return os.environ.get(name, default)


def default_model():
    return _secret("OPENROUTER_VISION_MODEL") or _secret("OPENROUTER_MODEL") or DEFAULT_MODEL


FIELD_HELP = """Field meanings (all computed on the most recent CLOSED candles of the chosen timeframe):
- rsi: RSI(14), 0-100.
- vol_ratio: last candle volume / average volume of the previous 20 candles.
- change_24h: 24h price change in %.
- price_vs_sma20, price_vs_sma50: % distance of price from the moving average (negative = below).
- dist_high_30: % below the 30-candle high (negative or 0). dist_low_30: % above the 30-candle low (positive or 0).
- bb_pos: position inside the Bollinger band (<0 below lower band, 0.5 middle, >1 above upper band).
- atr_pct: ATR(14) as % of price (volatility).
- adx: ADX(14), trend strength 0-100 (above 25 = strong trend).
- macd_hist_pct: MACD histogram as % of price (positive = bullish momentum).
- rs_vs_btc: coin's 20-candle return minus Bitcoin's 20-candle return, in % points (positive = stronger than BTC).
- score: bullish score 0-100. bear_score: bearish score 0-100."""

PATTERN_HELP = "Allowed pattern keys (use ONLY these exact strings):\n" + "\n".join(
    f"- {k}: {v}" for k, v in PATTERN_LABELS.items()
)

TEXT_SYSTEM = f"""You convert a crypto trader's request into a JSON scan spec for a scanner of Binance USDT pairs.
Reply with ONLY one JSON object, no markdown, in exactly this shape:
{{"explanation": "<one short sentence in Persian describing what will be scanned>",
 "timeframe": "1d" | "4h" | "1h",
 "direction": "bullish" | "bearish" | "neutral",
 "conditions": [{{"field": "<one of {FIELDS}>", "op": "<one of {OPS}>", "value": <number>}}],
 "patterns": [<zero or more allowed pattern keys>],
 "sort_by": "<one of {FIELDS}>"}}

{FIELD_HELP}

{PATTERN_HELP}

Rules: default timeframe is "1d". Never invent field or pattern names. If part of the request cannot be expressed,
mention that briefly in the Persian explanation. For bearish requests prefer sort_by "bear_score"."""

IMAGE_SYSTEM = f"""You are a careful technical-analysis assistant. The user uploads a screenshot of a price chart
(or a hand-drawn pattern). Turn it into a scan spec for a scanner that works on the most recent candles of
Binance USDT pairs.

Work through these steps before answering:
1. Decide whether the image is a price chart at all. If not, set "is_chart": false and leave the rest minimal.
2. Read all visible text: symbol, timeframe label, indicator readings (RSI, volume, MACD), price levels, drawn lines.
3. Trace the CLOSING-price line from left to right and output it as "price_path": exactly 40 numbers between 0 and 100
   (0 = lowest visible price, 100 = highest visible price), evenly spaced in time. Keep every major swing; do not
   smooth the structure away. Cover the part of the chart that forms the pattern of interest.
4. Identify the chart pattern(s) and the prevailing trend. Choose pattern keys ONLY from the allowed list.
5. Add numeric conditions ONLY when the image clearly supports them (for example an RSI label reading 28 -> rsi < 35;
   a clearly oversold/overbought indicator panel). Never invent values you cannot see.
6. Estimate how many candles are visible ("candles_visible") and the timeframe if a label or the candle spacing hints at it.

Reply with ONLY one JSON object, no markdown, in exactly this shape:
{{"is_chart": true,
 "explanation": "<2-3 short sentences in Persian: what you see and what will be scanned>",
 "trend": "up" | "down" | "sideways",
 "direction": "bullish" | "bearish" | "neutral",
 "timeframe_guess": "1d" | "4h" | "1h" | null,
 "candles_visible": <integer or null>,
 "price_path": [<40 numbers 0-100>],
 "patterns": [<zero or more allowed pattern keys>],
 "conditions": [{{"field": "<one of {FIELDS}>", "op": "<one of {OPS}>", "value": <number>}}],
 "sort_by": "<one of {FIELDS}>",
 "confidence": <0.0-1.0, how sure you are about the pattern and path>,
 "unsupported": "<Persian: parts of the image that cannot be scanned, or empty string>"}}

{FIELD_HELP}

{PATTERN_HELP}

Be honest: if the picture is blurry or ambiguous, lower "confidence" and say so in "unsupported"."""


# ------------------------------------------------------------------ helpers ---
def prep_image(data):
    """کوچک‌کردن عکس تا هم سریع‌تر و ارزان‌تر بشه، هم مدل بهتر بخونتش."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    im.thumbnail((1600, 1600))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue(), "image/jpeg"


def _parse_json(raw):
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    chunk = raw[start : end + 1]
    for candidate in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except Exception:  # noqa: BLE001
            continue
    return None


def _post(payload, key):
    return requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json=payload,
        timeout=120,
    )


def _chat(system, user_content, model):
    key = _secret("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("کلید OPENROUTER_API_KEY تو Secrets تنظیم نشده.")
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 3000,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_content}],
    }
    r = _post(payload, key)
    if r.status_code in (400, 422) and "response_format" in payload:  # بعضی مدل‌ها json_object رو نمی‌شناسن
        payload.pop("response_format")
        r = _post(payload, key)
    if r.status_code != 200:
        raise RuntimeError(f"خطای OpenRouter ({r.status_code}): {r.text[:300]}")
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"جواب نامعتبر از OpenRouter: {r.text[:200]}") from e
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def _ask(system, user_content, model):
    for _ in range(2):  # یک بار تلاش مجدد اگر جواب JSON درست نبود
        spec = _parse_json(_chat(system, user_content, model))
        if spec is not None:
            return spec
    raise RuntimeError("جواب هوش مصنوعی قابل‌فهم نبود. دوباره امتحان کن یا مدل قوی‌تری انتخاب کن.")


def _num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x.strip().replace("%", ""))
        except ValueError:
            return None
    return None


def sanitize_spec(spec):
    """هر چیزی که مدل برگردونده رو به یک دستور امن و معتبر تبدیل می‌کنه."""
    out = {
        "is_chart": spec.get("is_chart", True) is not False,
        "explanation": str(spec.get("explanation", "")).strip(),
        "unsupported": str(spec.get("unsupported", "") or "").strip(),
        "trend": spec.get("trend") if spec.get("trend") in ("up", "down", "sideways") else None,
        "direction": spec.get("direction") if spec.get("direction") in ("bullish", "bearish", "neutral") else "neutral",
    }
    tf = spec.get("timeframe") or spec.get("timeframe_guess")
    out["timeframe"] = tf if tf in TIMEFRAMES else None

    cv = _num(spec.get("candles_visible"))
    out["candles_visible"] = int(cv) if cv and 10 <= cv <= 500 else None

    conf = _num(spec.get("confidence"))
    out["confidence"] = min(max(conf, 0.0), 1.0) if conf is not None else None

    path = spec.get("price_path")
    clean = []
    if isinstance(path, list):
        clean = [v for v in (_num(p) for p in path) if v is not None]
    out["price_path"] = clean if len(clean) >= 10 and (max(clean) - min(clean)) > 5 else None

    conds = []
    for c in spec.get("conditions") or []:
        if not isinstance(c, dict):
            continue
        val = _num(c.get("value"))
        if c.get("field") in FIELDS and c.get("op") in OPS and val is not None:
            conds.append({"field": c["field"], "op": c["op"], "value": val})
    out["conditions"] = conds

    out["patterns"] = [p for p in (spec.get("patterns") or []) if p in PATTERNS]
    out["sort_by"] = spec.get("sort_by") if spec.get("sort_by") in FIELDS else (
        "bear_score" if out["direction"] == "bearish" else "score"
    )
    return out


# ------------------------------------------------------------------- public ---
def parse_text_request(text, model=None):
    spec = _ask(TEXT_SYSTEM, text, model or default_model())
    return sanitize_spec(spec)


def analyze_chart_image(image_bytes, note="", model=None):
    data, mime = prep_image(image_bytes)
    b64 = base64.b64encode(data).decode()
    content = [
        {"type": "text", "text": note.strip() or "Analyze the attached chart image and build the scan spec."},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
    ]
    spec = _ask(IMAGE_SYSTEM, content, model or default_model())
    return sanitize_spec(spec)
