import base64
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="اسکنر فرصت‌های کریپتو", page_icon="📈", layout="wide")

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;700;800&display=swap');

:root {
  --bg: #090b10;
  --surface: rgba(18, 21, 30, 0.72);
  --border: #232838;
  --text: #e8eaf0;
  --muted: #8a91a5;
  --accent: #7c7fff;
  --green: #34d399;
  --red: #f87171;
}

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Vazirmatn', system-ui, sans-serif !important;
}

/* ---------- animated background (pure CSS, no JS) ---------- */
.stApp { background: var(--bg); color: var(--text); }
.stApp::before {
  content: ""; position: fixed; inset: -25%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(620px circle at 18% 28%, rgba(124, 127, 255, 0.26), transparent 62%),
    radial-gradient(520px circle at 82% 18%, rgba(52, 211, 153, 0.16), transparent 62%),
    radial-gradient(720px circle at 62% 86%, rgba(56, 189, 248, 0.16), transparent 62%);
  filter: blur(24px);
  animation: drift 26s ease-in-out infinite alternate;
}
.stApp::after {
  content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
  background-size: 48px 48px;
  -webkit-mask-image: radial-gradient(ellipse at 50% 30%, #000 20%, transparent 75%);
          mask-image: radial-gradient(ellipse at 50% 30%, #000 20%, transparent 75%);
  animation: grid-move 40s linear infinite;
}
@keyframes drift {
  0%   { transform: translate3d(-4%, -2%, 0) scale(1); }
  50%  { transform: translate3d(5%, 4%, 0) scale(1.12); }
  100% { transform: translate3d(-2%, 6%, 0) scale(1.04); }
}
@keyframes grid-move { to { background-position: 48px 48px, 48px 48px; } }
@media (prefers-reduced-motion: reduce) {
  .stApp::before, .stApp::after { animation: none; }
}

[data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background: transparent !important; position: relative; z-index: 1; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 2.2rem; }

/* ---------- RTL text ---------- */
[data-testid="stMarkdownContainer"] p, h1, h2, h3, label, .stCaption { direction: rtl; text-align: right; }
textarea, input[type="text"] { direction: rtl; text-align: right; }

/* ---------- hero ---------- */
.hero { direction: rtl; text-align: right; margin-bottom: 1.4rem; }
.hero .badge {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 4px 12px; border: 1px solid var(--border); border-radius: 999px;
  background: var(--surface); color: var(--muted); font-size: 0.8rem;
}
.hero .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 0 0 rgba(52,211,153,.6); animation: pulse 2s infinite; }
@keyframes pulse { 70% { box-shadow: 0 0 0 9px rgba(52,211,153,0); } 100% { box-shadow: 0 0 0 0 rgba(52,211,153,0); } }
.hero h1 { font-size: 2.3rem; font-weight: 800; margin: 0.7rem 0 0.3rem; letter-spacing: -0.5px; }
.hero p { color: var(--muted); margin: 0; max-width: 640px; margin-inline-start: 0; line-height: 1.9; }
.disclaimer { direction: rtl; text-align: right; color: var(--muted); font-size: 0.78rem; margin: 0.6rem 0 1.4rem; }

/* ---------- tabs ---------- */
[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); direction: rtl; }
[data-baseweb="tab"] { background: transparent !important; color: var(--muted) !important; border-radius: 8px 8px 0 0; padding: 10px 18px; }
[aria-selected="true"][data-baseweb="tab"] { color: var(--text) !important; }
[data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px !important; }
[data-baseweb="tab-border"] { display: none; }

/* ---------- metrics ---------- */
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 14px 18px; backdrop-filter: blur(10px); direction: rtl; text-align: right;
}
[data-testid="stMetricLabel"] { color: var(--muted); justify-content: flex-start; }
[data-testid="stMetricValue"] { font-weight: 700; }

/* ---------- buttons ---------- */
.stButton > button {
  background: var(--accent); color: #fff; border: 0; border-radius: 10px;
  padding: 0.55rem 1.3rem; font-weight: 600; transition: filter .15s, transform .15s;
}
.stButton > button:hover { filter: brightness(1.12); transform: translateY(-1px); color: #fff; }
.stButton > button:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }

/* ---------- inputs ---------- */
textarea, input[type="text"], [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {
  background: rgba(18, 21, 30, 0.85) !important; border: 1px solid var(--border) !important;
  border-radius: 10px !important; color: var(--text) !important;
}
textarea:focus, input[type="text"]:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }
[data-testid="stSidebar"] { background: rgba(12, 14, 20, 0.92); border-left: 1px solid var(--border); }
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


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


import html as _html
import streamlit.components.v1 as components


def logo_urls(symbol):
    base = symbol[:-4].lower()
    primary = f"https://assets.coincap.io/assets/icons/{base}@2x.png"
    fallback = f"https://cdn.jsdelivr.net/gh/spothq/cryptocurrency-icons@master/128/color/{base}.png"
    return primary, fallback


def fmt_price(p):
    if p >= 1000:
        return f"{p:,.2f}"
    if p >= 1:
        return f"{p:,.3f}"
    if p >= 0.01:
        return f"{p:.4f}"
    return f"{p:.8f}".rstrip("0")


TABLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap');
* { box-sizing: border-box; }
body { margin: 0; background: transparent; color: #e8eaf0; font-family: 'Vazirmatn', system-ui, sans-serif; direction: rtl; }
.wrap { border: 1px solid #232838; border-radius: 14px; background: rgba(18,21,30,.72); overflow: hidden; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: right; color: #8a91a5; font-weight: 500; padding: 12px 14px; border-bottom: 1px solid #232838; position: sticky; top: 0; background: #12151e; z-index: 1; white-space: nowrap; }
td { padding: 10px 14px; border-bottom: 1px solid #1a1e2b; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: rgba(124,127,255,.07); }
.coin { display: flex; align-items: center; gap: 10px; }
.coin img, .coin .ph { width: 30px; height: 30px; border-radius: 50%; flex: none; background: #1c2130; }
.coin .ph { display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 13px; color: #aab; }
.coin b { font-weight: 700; }
.coin small { display: block; color: #8a91a5; font-size: 11.5px; direction: ltr; text-align: right; }
.num { direction: ltr; text-align: right; font-variant-numeric: tabular-nums; }
.up { color: #34d399; } .down { color: #f87171; }
.score { display: flex; align-items: center; gap: 8px; min-width: 110px; }
.bar { flex: 1; height: 6px; border-radius: 4px; background: #1c2130; overflow: hidden; }
.bar i { display: block; height: 100%; border-radius: 4px; }
.chips { display: flex; flex-wrap: wrap; gap: 5px; white-space: normal; min-width: 180px; }
.chip { padding: 2px 9px; border-radius: 999px; font-size: 11.5px; background: rgba(124,127,255,.14); color: #b8baff; border: 1px solid rgba(124,127,255,.25); }
</style>
"""

TABLE_JS = """
<script>
document.addEventListener('error', function (e) {
  var img = e.target;
  if (img.tagName !== 'IMG') return;
  if (img.dataset.fb && !img.dataset.tried) { img.dataset.tried = 1; img.src = img.dataset.fb; return; }
  var d = document.createElement('div'); d.className = 'ph'; d.textContent = img.dataset.l || '?';
  img.replaceWith(d);
}, true);
</script>
"""


def show_table(df):
    if df.empty:
        st.info("هیچ ارزی با این شرایط پیدا نشد.")
        return
    rows_html = []
    for _, r in df.iterrows():
        base = r["symbol"][:-4]
        p1, p2 = logo_urls(r["symbol"])
        chg = r["change_24h"]
        sc = int(r["score"])
        color = "#34d399" if sc >= 60 else "#fbbf24" if sc >= 30 else "#6b7280"
        chips = "".join(f'<span class="chip">{_html.escape(s)}</span>' for s in str(r["signals"]).split("، ") if s)
        rows_html.append(
            f"<tr>"
            f'<td><div class="coin"><img src="{p1}" data-fb="{p2}" data-l="{_html.escape(base[:1])}" loading="lazy" alt="">'
            f"<div><b>{_html.escape(base)}</b><small>{_html.escape(r['symbol'])}</small></div></div></td>"
            f'<td class="num">{fmt_price(r["price"])}</td>'
            f'<td class="num {"up" if chg >= 0 else "down"}">{chg:+.2f}%</td>'
            f'<td class="num">{r["rsi"]:.1f}</td>'
            f'<td class="num">{r["vol_ratio"]:.2f}x</td>'
            f'<td><div class="score"><span class="num">{sc}</span><div class="bar"><i style="width:{sc}%;background:{color}"></i></div></div></td>'
            f'<td><div class="chips">{chips}</div></td>'
            f"</tr>"
        )
    html_doc = (
        TABLE_CSS
        + '<div class="wrap"><table><thead><tr><th>ارز</th><th>قیمت (USDT)</th><th>۲۴ساعته</th><th>RSI</th>'
        + "<th>نسبت حجم</th><th>امتیاز</th><th>سیگنال‌ها</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
        + TABLE_JS
    )
    height = min(70 + 58 * len(df), 760)
    components.html(html_doc, height=height, scrolling=True)


# -------------------------------------------------------------------- UI ---
st.markdown(
    """
    <div class="hero">
      <span class="badge"><span class="dot"></span> داده‌ی زنده از بایننس</span>
      <h1>اسکنر فرصت‌های بازار کریپتو</h1>
      <p>۱۰۰ ارز برتر رو با اندیکاتورها و الگوهای کندلی اسکن می‌کنه. با چت یا عکس هم می‌تونی الگوی دلخواهت رو پیدا کنی.</p>
    </div>
    <div class="disclaimer">این برنامه صرفاً آموزشی است و توصیه‌ی مالی نیست. فقط داده‌ی عمومی بایننس را می‌خواند و هیچ معامله‌ای انجام نمی‌دهد.</div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("تنظیمات")
    interval = st.selectbox("بازه‌ی زمانی کندل‌ها", ["1d", "4h", "1h"], index=0)
    if st.button("به‌روزرسانی داده"):
        st.cache_data.clear()

try:
    with st.spinner("در حال گرفتن داده‌ی ۱۰۰ ارز برتر از بایننس... (بار اول ۳۰ تا ۶۰ ثانیه طول می‌کشه)"):
        table = build_table(interval)
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

best = table.sort_values("score", ascending=False).iloc[0] if not table.empty else None
m1, m2, m3 = st.columns(3)
m1.metric("ارز اسکن‌شده", len(table))
m2.metric("فرصت با امتیاز ۵۰ به بالا", int((table["score"] >= 50).sum()))
m3.metric("قوی‌ترین امتیاز", f"{best['symbol'][:-4]} · {int(best['score'])}" if best is not None else "-")
st.write("")

tab1, tab2, tab3 = st.tabs(["فرصت‌های روز", "اسکن با چت", "اسکن با عکس"])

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
