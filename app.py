import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="اسکنر فرصت‌های کریپتو", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMarkdownContainer"] p, h1, h2, h3 {direction: rtl; text-align: right;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Binance ---
# آدرس‌های عمومی بایننس برای داده‌ی بازار (بدون نیاز به کلید). اولی معمولا از سرور آمریکا هم جواب می‌ده.
BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api-gcp.binance.com",
]
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "USDE", "BUSD", "AEUR", "XUSD", "USD1", "PYUSD", "UST"}


def api_get(path, params=None):
    last_err = None
    for base in BASE_URLS:
        try:
            r = requests.get(base + path, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
            last_err = f"{base} -> HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{base} -> {e}"
    raise RuntimeError(f"اتصال به بایننس ممکن نشد. آخرین خطا: {last_err}")


def top_symbols(n=100):
    tickers = api_get("/api/v3/ticker/24hr")
    rows = []
    for t in tickers:
        s = t["symbol"]
        if not s.endswith("USDT"):
            continue
        base = s[:-4]
        if base in STABLES:
            continue
        rows.append(
            {
                "symbol": s,
                "price": float(t["lastPrice"]),
                "change_24h": float(t["priceChangePercent"]),
                "quote_volume": float(t["quoteVolume"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("quote_volume", ascending=False).head(n)
    return df.reset_index(drop=True)


def fetch_klines(symbol, interval, limit=120):
    data = api_get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    df = pd.DataFrame(
        data,
        columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "ig"],
    )
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.iloc[:-1]  # کندل آخر هنوز بسته نشده، حذفش می‌کنیم


# -------------------------------------------------------------- Indicators ---
def analyze(df):
    if len(df) < 60:
        return None
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - 100 / (1 + rs)).iloc[-1])

    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    std20 = c.rolling(20).std()
    upper, lower = sma20 + 2 * std20, sma20 - 2 * std20
    bb_pos = float((c.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1]))

    vol_ratio = float(v.iloc[-1] / v.iloc[-21:-1].mean())

    last_o, last_c, last_h, last_l = o.iloc[-1], c.iloc[-1], h.iloc[-1], l.iloc[-1]
    prev_o, prev_c = o.iloc[-2], c.iloc[-2]
    body = abs(last_c - last_o)
    lower_wick = min(last_o, last_c) - last_l
    upper_wick = last_h - max(last_o, last_c)

    return {
        "rsi": rsi,
        "vol_ratio": vol_ratio,
        "price_vs_sma20": float((last_c / sma20.iloc[-1] - 1) * 100),
        "price_vs_sma50": float((last_c / sma50.iloc[-1] - 1) * 100),
        "dist_high_30d": float((last_c / h.iloc[-30:].max() - 1) * 100),
        "dist_low_30d": float((last_c / l.iloc[-30:].min() - 1) * 100),
        "bb_pos": bb_pos,
        "sma20_above_sma50": bool(sma20.iloc[-1] > sma50.iloc[-1]),
        # الگوها (روی آخرین کندل بسته‌شده)
        "bullish_engulfing": bool(prev_c < prev_o and last_c > last_o and last_o <= prev_c and last_c >= prev_o),
        "bearish_engulfing": bool(prev_c > prev_o and last_c < last_o and last_o >= prev_c and last_c <= prev_o),
        "hammer": bool(body > 0 and lower_wick >= 2 * body and upper_wick <= body),
        "golden_cross": bool(sma20.iloc[-2] <= sma50.iloc[-2] and sma20.iloc[-1] > sma50.iloc[-1]),
        "death_cross": bool(sma20.iloc[-2] >= sma50.iloc[-2] and sma20.iloc[-1] < sma50.iloc[-1]),
        "breakout_20d": bool(last_c > h.iloc[-21:-1].max()),
        "breakdown_20d": bool(last_c < l.iloc[-21:-1].min()),
    }


def score_row(r):
    s, reasons = 0, []
    if r["rsi"] < 30:
        s += 30; reasons.append("RSI اشباع فروش")
    elif r["rsi"] < 40:
        s += 10; reasons.append("RSI پایین")
    if r["vol_ratio"] >= 2:
        s += 25; reasons.append("حجم ۲ برابر")
    elif r["vol_ratio"] >= 1.5:
        s += 10; reasons.append("حجم بالا")
    if r["price_vs_sma20"] > 0 and r["sma20_above_sma50"]:
        s += 15; reasons.append("روند صعودی")
    if r["golden_cross"]:
        s += 20; reasons.append("تقاطع طلایی")
    if r["breakout_20d"]:
        s += 20; reasons.append("شکست سقف ۲۰ روزه")
    if r["bullish_engulfing"]:
        s += 10; reasons.append("انگالفینگ صعودی")
    if r["hammer"]:
        s += 10; reasons.append("چکش")
    if r["bb_pos"] < 0:
        s += 10; reasons.append("زیر باند بولینجر")
    return min(s, 100), "، ".join(reasons)


@st.cache_data(ttl=300, show_spinner=False)
def build_table(interval, n=100):
    top = top_symbols(n)

    def work(sym):
        try:
            return analyze(fetch_klines(sym, interval))
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(work, top["symbol"]))

    rows = []
    for (_, t), res in zip(top.iterrows(), results):
        if res is None:
            continue
        row = {**t.to_dict(), **res}
        row["score"], row["signals"] = score_row(row)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- LLM ---
FIELDS = [
    "rsi", "vol_ratio", "change_24h", "price_vs_sma20", "price_vs_sma50",
    "dist_high_30d", "dist_low_30d", "bb_pos", "score",
]
PATTERNS = [
    "bullish_engulfing", "bearish_engulfing", "hammer", "golden_cross",
    "death_cross", "breakout_20d", "breakdown_20d", "sma20_above_sma50",
]
OPS = [">", "<", ">=", "<=", "=="]

SYSTEM_PROMPT = f"""You convert a crypto trader's request (text and/or a chart image) into a JSON scan spec.
Reply with ONLY a JSON object, no markdown, in this exact shape:
{{"explanation": "<one short sentence in Persian describing what you will scan>",
 "timeframe": "1d" | "4h" | "1h",
 "conditions": [{{"field": "<one of {FIELDS}>", "op": "<one of {OPS}>", "value": <number>}}],
 "patterns": [<zero or more of {PATTERNS}>],
 "sort_by": "<one of {FIELDS}>"}}
Field meanings: rsi = RSI(14) 0-100; vol_ratio = last candle volume / 20-candle average volume;
change_24h = 24h price change %; price_vs_sma20/50 = % distance of price from the moving average;
dist_high_30d = % below the 30-candle high (negative number); dist_low_30d = % above the 30-candle low;
bb_pos = position in Bollinger band (<0 below lower band, >1 above upper band); score = overall score 0-100.
If the image shows a chart pattern, translate it to the closest listed patterns/conditions and say in the
explanation which part could not be expressed. Default timeframe is "1d". Never invent field names."""


def ask_llm(text, image_bytes=None, image_type="image/png"):
    key = st.secrets.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("کلید OPENROUTER_API_KEY تو Secrets تنظیم نشده.")
    model = st.secrets.get("OPENROUTER_MODEL", "google/gemini-2.5-flash")

    content = [{"type": "text", "text": text or "Analyze the attached chart image and build the scan spec."}]
    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{image_type};base64,{b64}"}})

    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
        },
        timeout=90,
    )
    if r.status_code != 200:
        raise RuntimeError(f"خطای OpenRouter ({r.status_code}): {r.text[:300]}")
    raw = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise RuntimeError("جواب هوش مصنوعی قابل‌فهم نبود.")
    return json.loads(m.group(0))


def apply_spec(df, spec):
    out = df.copy()
    for cnd in spec.get("conditions", []):
        f, op, val = cnd.get("field"), cnd.get("op"), cnd.get("value")
        if f not in FIELDS or op not in OPS or not isinstance(val, (int, float)):
            continue
        col = out[f]
        mask = {">": col > val, "<": col < val, ">=": col >= val, "<=": col <= val, "==": col == val}[op]
        out = out[mask]
    for p in spec.get("patterns", []):
        if p in PATTERNS:
            out = out[out[p]]
    sort_by = spec.get("sort_by") if spec.get("sort_by") in FIELDS else "score"
    return out.sort_values(sort_by, ascending=(sort_by in ("rsi",)))


COLS = {
    "symbol": "ارز", "price": "قیمت", "change_24h": "تغییر ۲۴ساعته٪", "rsi": "RSI",
    "vol_ratio": "نسبت حجم", "score": "امتیاز", "signals": "سیگنال‌ها",
}


def show_table(df):
    if df.empty:
        st.info("هیچ ارزی با این شرایط پیدا نشد.")
        return
    view = df[list(COLS)].rename(columns=COLS).round(2)
    st.dataframe(view, use_container_width=True, hide_index=True)


# -------------------------------------------------------------------- UI ---
st.title("📈 اسکنر فرصت‌های بازار کریپتو (بایننس)")
st.caption("⚠️ این برنامه صرفاً آموزشی است و توصیه‌ی مالی نیست. فقط داده‌ی عمومی بایننس را می‌خواند و هیچ معامله‌ای انجام نمی‌دهد.")

with st.sidebar:
    st.header("تنظیمات")
    interval = st.selectbox("بازه‌ی زمانی کندل‌ها", ["1d", "4h", "1h"], index=0)
    if st.button("🔄 به‌روزرسانی داده"):
        st.cache_data.clear()

try:
    with st.spinner("در حال گرفتن داده‌ی ۱۰۰ ارز برتر از بایننس... (بار اول ۳۰ تا ۶۰ ثانیه طول می‌کشه)"):
        table = build_table(interval)
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

tab1, tab2, tab3 = st.tabs(["🏆 فرصت‌های روز", "💬 اسکن با چت", "🖼️ اسکن با عکس"])

with tab1:
    st.subheader("بالاترین امتیازها")
    min_score = st.slider("حداقل امتیاز", 0, 100, 30)
    show_table(table[table["score"] >= min_score].sort_values("score", ascending=False))
    with st.expander("امتیاز چطوری حساب می‌شه؟"):
        st.markdown(
            "- RSI زیر ۳۰: ۳۰ امتیاز (زیر ۴۰: ۱۰)\n- حجم ۲ برابر میانگین: ۲۵ امتیاز (۱.۵ برابر: ۱۰)\n"
            "- روند صعودی (قیمت بالای SMA20 و SMA20 بالای SMA50): ۱۵ امتیاز\n- تقاطع طلایی: ۲۰ امتیاز\n"
            "- شکست سقف ۲۰ روزه: ۲۰ امتیاز\n- انگالفینگ صعودی یا چکش: ۱۰ امتیاز\n- زیر باند پایین بولینجر: ۱۰ امتیاز"
        )

with tab2:
    st.subheader("به زبان خودت بگو دنبال چی بگردم")
    st.caption("مثال: ارزهایی که RSI زیر ۳۰ دارن و حجمشون ۲ برابر شده")
    q = st.text_area("درخواست تریدر", key="q_text")
    if st.button("اسکن کن", key="scan_text") and q.strip():
        try:
            with st.spinner("هوش مصنوعی درخواست رو تبدیل می‌کنه..."):
                spec = ask_llm(q)
            tf = spec.get("timeframe", interval)
            data = build_table(tf if tf in ("1d", "4h", "1h") else interval)
            st.success(spec.get("explanation", ""))
            show_table(apply_spec(data, spec))
            with st.expander("دستور فنی ساخته‌شده"):
                st.json(spec)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

with tab3:
    st.subheader("عکس چارت یا الگو رو آپلود کن")
    st.caption("هوش مصنوعی عکس رو به نزدیک‌ترین الگوها و شرط‌های قابل‌اسکن تبدیل می‌کنه. الگوهای مبهم دقت کمتری دارن.")
    img = st.file_uploader("عکس", type=["png", "jpg", "jpeg", "webp"])
    note = st.text_input("توضیح اضافه (اختیاری)")
    if img is not None:
        st.image(img, width=400)
    if st.button("اسکن کن", key="scan_img") and img is not None:
        try:
            with st.spinner("هوش مصنوعی عکس رو بررسی می‌کنه..."):
                spec = ask_llm(note, img.getvalue(), img.type or "image/png")
            tf = spec.get("timeframe", interval)
            data = build_table(tf if tf in ("1d", "4h", "1h") else interval)
            st.success(spec.get("explanation", ""))
            show_table(apply_spec(data, spec))
            with st.expander("دستور فنی ساخته‌شده"):
                st.json(spec)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
