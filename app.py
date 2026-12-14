import html as _html
import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

from ai import TIMEFRAMES, analyze_chart_image, default_model, parse_text_request
from engine import (
    BULL_CATEGORIES,
    PATTERN_LABELS,
    add_indicators,
    add_similarity,
    apply_spec,
    build_table,
    chart_klines,
    explain_bull,
    levels,
    _norm01,
    _resample,
)

st.set_page_config(page_title="اسکنر فرصت‌های کریپتو", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------- Font ---
HERE = Path(__file__).parent
ASSETS = HERE / "assets"


@st.cache_resource
def load_font_b64():
    """فونت وزیرمتن از assets/font.b64 خونده می‌شه. اگه نبود، یک بار از فایل قدیمی app_old.py استخراجش می‌کنیم."""
    cached = ASSETS / "font.b64"
    if cached.exists():
        return cached.read_text().strip()
    for name in ("app_old.py", "app_backup.py"):
        src = HERE / name
        if src.exists():
            m = re.search(r'FONT_B64\s*=\s*"([^"]+)"', src.read_text(encoding="utf-8"))
            if m:
                ASSETS.mkdir(exist_ok=True)
                cached.write_text(m.group(1))
                return m.group(1)
    return ""


_b64 = load_font_b64()
FONT_FACE = (
    "@font-face{font-family:'VazirLocal';font-style:normal;font-weight:100 900;font-display:swap;"
    "src:url(data:font/woff2;base64," + _b64 + ") format('woff2');}"
    if _b64 else ""
)

THEME_CSS = """
<style>
/*FONT_FACE*/
:root { --bg:#090b10; --surface:rgba(18,21,30,.72); --border:#232838; --text:#e8eaf0; --muted:#8a91a5;
        --accent:#7c7fff; --green:#34d399; --red:#f87171; --amber:#fbbf24; }
html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp li, .stApp a,
[data-testid="stMarkdownContainer"] *, [data-testid="stMetric"] *, [data-baseweb="tab"] *,
[data-baseweb="select"] *, [data-testid="stSidebar"] *, [data-testid="stExpander"] summary p {
  font-family: 'VazirLocal', Vazirmatn, Tahoma, system-ui, sans-serif !important;
}
[data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}
body { font-feature-settings: "kern", "liga"; -webkit-font-smoothing: antialiased; }
.stApp p, .stApp label { line-height: 1.9; }

.stApp { background: var(--bg); color: var(--text); }
.stApp::before {
  content:""; position:fixed; inset:-25%; z-index:0; pointer-events:none;
  background:
    radial-gradient(620px circle at 18% 28%, rgba(124,127,255,.26), transparent 62%),
    radial-gradient(520px circle at 82% 18%, rgba(52,211,153,.16), transparent 62%),
    radial-gradient(720px circle at 62% 86%, rgba(56,189,248,.16), transparent 62%);
  filter: blur(24px); animation: drift 26s ease-in-out infinite alternate;
}
.stApp::after {
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size:48px 48px;
  -webkit-mask-image: radial-gradient(ellipse at 50% 30%, #000 20%, transparent 75%);
          mask-image: radial-gradient(ellipse at 50% 30%, #000 20%, transparent 75%);
  animation: grid-move 40s linear infinite;
}
@keyframes drift { 0%{transform:translate3d(-4%,-2%,0) scale(1)} 50%{transform:translate3d(5%,4%,0) scale(1.12)} 100%{transform:translate3d(-2%,6%,0) scale(1.04)} }
@keyframes grid-move { to { background-position: 48px 48px, 48px 48px; } }
@media (prefers-reduced-motion: reduce) { .stApp::before, .stApp::after { animation: none; } }

[data-testid="stAppViewContainer"], [data-testid="stMain"], .main { background: transparent !important; position: relative; z-index: 1; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], footer, #MainMenu { visibility: hidden; }
/* دکمه‌ی باز و بسته کردن سایدبار نباید مخفی بشه */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] * , [data-testid="stExpandSidebarButton"] * {
  visibility: visible !important; opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
  z-index: 999999 !important; color: var(--text) !important;
}
.block-container { max-width: 1180px; padding-top: 2.2rem; }

[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, h1, h2, h3, label, .stCaption,
[data-testid="stCaptionContainer"], [data-testid="stAlert"] p, [data-testid="stExpander"] p,
[data-testid="stExpander"] li, [data-testid="stWidgetLabel"] p, .stRadio label, .stSlider label {
  direction: rtl; text-align: right; unicode-bidi: plaintext;
}
[data-testid="stMarkdownContainer"] ul, [data-testid="stMarkdownContainer"] ol { direction: rtl; padding-right: 1.4rem; padding-left: 0; }
[data-testid="stAlert"] { direction: rtl; }
[data-testid="stRadio"] [role="radiogroup"] { direction: rtl; }
[data-testid="stExpander"] summary { direction: rtl; }
textarea, input[type="text"] { direction: rtl; text-align: right; }

.hero { direction: rtl; text-align: right; margin-bottom: 1.4rem; }
.hero .badge { display:inline-flex; align-items:center; gap:8px; padding:4px 12px; border:1px solid var(--border);
  border-radius:999px; background:var(--surface); color:var(--muted); font-size:.8rem; }
.hero .dot { width:8px; height:8px; border-radius:50%; background:var(--green); box-shadow:0 0 0 0 rgba(52,211,153,.6); animation:pulse 2s infinite; }
@keyframes pulse { 70%{box-shadow:0 0 0 9px rgba(52,211,153,0)} 100%{box-shadow:0 0 0 0 rgba(52,211,153,0)} }
.hero h1 { font-size:2.3rem; font-weight:800; margin:.7rem 0 .3rem; }
.hero p { color:var(--muted); margin:0; max-width:680px; line-height:1.9; }
.disclaimer { direction:rtl; text-align:right; color:var(--muted); font-size:.78rem; margin:.6rem 0 1.4rem; }

[data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--border); direction:rtl; }
[data-baseweb="tab"] { background:transparent !important; color:var(--muted) !important; border-radius:8px 8px 0 0; padding:10px 18px; }
[aria-selected="true"][data-baseweb="tab"] { color:var(--text) !important; }
[data-baseweb="tab-highlight"] { background:var(--accent) !important; height:2px !important; }
[data-baseweb="tab-border"] { display:none; }

[data-testid="stMetric"] { background:var(--surface); border:1px solid var(--border); border-radius:14px;
  padding:14px 18px; backdrop-filter:blur(10px); direction:rtl; text-align:right; }
[data-testid="stMetricLabel"] { color:var(--muted); justify-content:flex-start; }
[data-testid="stMetricValue"] { font-weight:700; }

.stButton > button, .stDownloadButton > button { background:var(--accent); color:#fff; border:0; border-radius:10px;
  padding:.55rem 1.3rem; font-weight:600; transition:filter .15s, transform .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { filter:brightness(1.12); transform:translateY(-1px); color:#fff; }
.stButton > button:focus-visible { outline:2px solid #fff; outline-offset:2px; }

textarea, input[type="text"], [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {
  background:rgba(18,21,30,.85) !important; border:1px solid var(--border) !important; border-radius:10px !important; color:var(--text) !important; }
textarea:focus, input[type="text"]:focus { border-color:var(--accent) !important; box-shadow:0 0 0 1px var(--accent) !important; }
[data-testid="stSidebar"] { background:rgba(12,14,20,.92); border-left:1px solid var(--border); }
[data-testid="stExpander"] { background:var(--surface); border:1px solid var(--border); border-radius:12px; }

.card { direction:rtl; text-align:right; background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px 18px; margin:10px 0; }
.card p { margin:0 0 8px; line-height:1.9; unicode-bidi:plaintext; }
.tags { display:flex; flex-wrap:wrap; gap:6px; }
.tag { padding:2px 10px; border-radius:999px; font-size:.78rem; background:rgba(124,127,255,.14); color:#b8baff; border:1px solid rgba(124,127,255,.25); }
.tag.g { background:rgba(52,211,153,.12); color:#6ee7b7; border-color:rgba(52,211,153,.3); }
.tag.r { background:rgba(248,113,113,.12); color:#fca5a5; border-color:rgba(248,113,113,.3); }
.tag.a { background:rgba(251,191,36,.12); color:#fcd34d; border-color:rgba(251,191,36,.3); }
</style>
"""
st.markdown(THEME_CSS.replace("/*FONT_FACE*/", FONT_FACE), unsafe_allow_html=True)

GREEN, RED, ACCENT = "#34d399", "#f87171", "#7c7fff"


# ------------------------------------------------------------- Table (HTML) ---
def logo_urls(symbol):
    base = symbol[:-4].lower()
    return (
        f"https://assets.coincap.io/assets/icons/{base}@2x.png",
        f"https://cdn.jsdelivr.net/gh/spothq/cryptocurrency-icons@master/128/color/{base}.png",
    )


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
/*FONT_FACE*/
* { box-sizing: border-box; }
html { color-scheme: dark; }
body { margin:0; background:transparent; color:#e8eaf0; font-family:'VazirLocal',Vazirmatn,Tahoma,system-ui,sans-serif; direction:rtl; }
.wrap { border:1px solid #232838; border-radius:14px; background:rgba(18,21,30,.72); overflow:hidden; }
table { width:100%; border-collapse:collapse; font-size:14px; }
th { text-align:right; color:#8a91a5; font-weight:500; padding:12px 14px; border-bottom:1px solid #232838; position:sticky; top:0; background:#12151e; z-index:1; white-space:nowrap; }
td { padding:10px 14px; border-bottom:1px solid #1a1e2b; white-space:nowrap; }
tr:last-child td { border-bottom:0; }
tbody tr:hover { background:rgba(124,127,255,.07); }
.coin { display:flex; align-items:center; gap:10px; }
.coin img, .coin .ph { width:30px; height:30px; border-radius:50%; flex:none; background:#1c2130; }
.coin .ph { display:flex; align-items:center; justify-content:center; font-weight:700; font-size:13px; color:#aab; }
.coin b { font-weight:700; }
.coin small { display:block; color:#8a91a5; font-size:11.5px; direction:ltr; text-align:right; }
.num { direction:ltr; text-align:right; font-variant-numeric:tabular-nums; }
.up { color:#34d399; } .down { color:#f87171; }
.score { display:flex; align-items:center; gap:8px; min-width:110px; }
.bar { flex:1; height:6px; border-radius:4px; background:#1c2130; overflow:hidden; }
.bar i { display:block; height:100%; border-radius:4px; }
.chips { display:flex; flex-wrap:wrap; gap:5px; white-space:normal; min-width:180px; }
.chip { padding:2px 9px; border-radius:999px; font-size:11.5px; background:rgba(124,127,255,.14); color:#b8baff; border:1px solid rgba(124,127,255,.25); }
.chip.bear { background:rgba(248,113,113,.12); color:#fca5a5; border-color:rgba(248,113,113,.3); }
.chip.hit { background:rgba(52,211,153,.14); color:#6ee7b7; border-color:rgba(52,211,153,.35); }
</style>
"""
TABLE_JS = """
<script>
document.addEventListener('error', function (e) {
  var img = e.target; if (img.tagName !== 'IMG') return;
  if (img.dataset.fb && !img.dataset.tried) { img.dataset.tried = 1; img.src = img.dataset.fb; return; }
  var d = document.createElement('div'); d.className = 'ph'; d.textContent = img.dataset.l || '?'; img.replaceWith(d);
}, true);
</script>
"""


def show_table(df, mode="bull"):
    if df.empty:
        st.info("هیچ ارزی با این شرایط پیدا نشد.")
        return
    bear = mode == "bear"
    score_col, sig_col = ("bear_score", "bear_signals") if bear else ("score", "signals")
    has_sim = "similarity" in df.columns
    rows_html = []
    for _, r in df.iterrows():
        base = r["symbol"][:-4]
        p1, p2 = logo_urls(r["symbol"])
        chg = r["change_24h"]
        sc = int(r[score_col])
        if bear:
            color = "#f87171" if sc >= 60 else "#fbbf24" if sc >= 30 else "#6b7280"
        else:
            color = "#34d399" if sc >= 60 else "#fbbf24" if sc >= 30 else "#6b7280"
        chips = ""
        hits = str(r.get("img_hits", "") or "")
        chips += "".join(f'<span class="chip hit">{_html.escape(s)}</span>' for s in hits.split("، ") if s)
        cls = "chip bear" if bear else "chip"
        chips += "".join(f'<span class="{cls}">{_html.escape(s)}</span>' for s in str(r[sig_col]).split("، ") if s)
        if not bear:
            chips += "".join(
                f'<span class="chip" style="background:rgba(251,191,36,.12);color:#fcd34d;border-color:rgba(251,191,36,.3)">'
                f"{_html.escape(s)}</span>"
                for s in str(r.get("warnings", "") or "").split("، ") if s
            )
        type_td = ""
        if bear and "risk_type" in df.columns:
            rt = str(r["risk_type"])
            rc = "#fbbf24" if rt.startswith("اشباع") else "#f87171" if rt.startswith("ضعف") else "#8a91a5"
            type_td = f'<td style="color:{rc};font-weight:600">{_html.escape(rt)}</td>'
        sim_td = ""
        if has_sim:
            sv = float(r["similarity"])
            sim_td = (f'<td><div class="score"><span class="num">{sv:.0f}%</span><div class="bar"><i '
                      f'style="width:{min(sv,100):.0f}%;background:#7c7fff"></i></div></div></td>')
        rows_html.append(
            "<tr>"
            f'<td><div class="coin"><img src="{p1}" data-fb="{p2}" data-l="{_html.escape(base[:1])}" loading="lazy" alt="">'
            f"<div><b>{_html.escape(base)}</b><small>{_html.escape(r['symbol'])}</small></div></div></td>"
            f'<td class="num">{fmt_price(r["price"])}</td>'
            f'<td class="num {"up" if chg >= 0 else "down"}">{chg:+.2f}%</td>'
            f'<td class="num">{r["rsi"]:.1f}</td>'
            f'<td class="num">{r["vol_ratio"]:.2f}x</td>'
            f'<td><div class="score"><span class="num">{sc}</span><div class="bar"><i style="width:{sc}%;background:{color}"></i></div></div></td>'
            f"{type_td}{sim_td}"
            f'<td><div class="chips">{chips}</div></td>'
            "</tr>"
        )
    sim_th = "<th>شباهت شکل</th>" if has_sim else ""
    score_th = "امتیاز ریسک" if bear else "امتیاز"
    if bear and "risk_type" in df.columns:
        sim_th = "<th>نوع ریسک</th>" + sim_th
    html_doc = (
        TABLE_CSS.replace("/*FONT_FACE*/", FONT_FACE)
        + '<div class="wrap"><table><thead><tr><th>ارز</th><th>قیمت (USDT)</th><th>۲۴ساعته</th><th>RSI</th>'
        + f"<th>نسبت حجم</th><th>{score_th}</th>{sim_th}<th>سیگنال‌ها</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
        + TABLE_JS
    )
    components.html(html_doc, height=min(70 + 58 * len(df), 760), scrolling=True)


def csv_button(df, name, key):
    if df.empty:
        return
    data = df.drop(columns=[c for c in ("closes", "score_detail") if c in df.columns]).to_csv(index=False).encode("utf-8-sig")
    st.download_button("دانلود CSV", data, file_name=name, mime="text/csv", key=key)


# ------------------------------------------------------------------ Charts ---
def make_chart(symbol, interval):
    d = add_indicators(chart_klines(symbol, interval)).tail(150)
    x = d["time"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.16, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=x, open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="قیمت",
        increasing_line_color=GREEN, decreasing_line_color=RED,
        increasing_fillcolor=GREEN, decreasing_fillcolor=RED), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["sma20"], name="SMA20", line=dict(color="#fbbf24", width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["sma50"], name="SMA50", line=dict(color="#38bdf8", width=1.3)), row=1, col=1)
    for col, nm in (("bb_up", "باند بالا"), ("bb_lo", "باند پایین")):
        fig.add_trace(go.Scatter(x=x, y=d[col], name=nm, line=dict(color="rgba(160,165,190,.55)", width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Bar(x=x, y=d["volume"], name="حجم", marker_color=np.where(d["close"] >= d["open"], GREEN, RED),
                         opacity=0.55, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=d["rsi"], name="RSI", line=dict(color=ACCENT, width=1.5), showlegend=False), row=3, col=1)
    for y, c in ((70, RED), (30, GREEN)):
        fig.add_hline(y=y, line_dash="dot", line_color=c, opacity=0.6, row=3, col=1)
    fig.update_layout(
        template="plotly_dark", height=680, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.03, x=0), hovermode="x unified",
        font=dict(family="VazirLocal, Tahoma, sans-serif"),
    )
    fig.update_xaxes(rangeslider_visible=False, gridcolor="#1a1e2b")
    fig.update_yaxes(gridcolor="#1a1e2b")
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return fig


def tags_html(items, cls=""):
    return "".join(f'<span class="tag {cls}">{_html.escape(str(i))}</span>' for i in items)


def breakdown_html(row):
    det = row["score_detail"]
    bars = ""
    for key, (label, cap) in BULL_CATEGORIES.items():
        pts = det["cats"][key]
        pct = int(pts / cap * 100)
        color = "#34d399" if pct >= 60 else "#fbbf24" if pct > 0 else "#4b5563"
        bars += (
            f'<div style="display:flex;align-items:center;gap:10px;margin:5px 0">'
            f'<span style="width:110px">{label}</span>'
            f'<div style="flex:1;height:7px;border-radius:4px;background:#1c2130;overflow:hidden">'
            f'<i style="display:block;height:100%;width:{pct}%;background:{color}"></i></div>'
            f'<span style="direction:ltr;width:48px;text-align:left">{pts}/{cap}</span></div>'
        )
    if det["penalty"]:
        bars += f'<div style="color:#fcd34d;margin-top:6px">جریمه‌ی ریسک: {det["penalty"]}</div>'
    lv = levels(row)
    return (
        f'<div class="card"><p>{_html.escape(explain_bull(row))}</p>{bars}'
        f'<p style="margin-top:10px;color:#8a91a5;font-size:.85rem">سطوح راهنمای آموزشی بر پایه‌ی نوسان (ATR): '
        f'حد ضرر ≈ {fmt_price(lv["stop"])} | هدف با نسبت ۱ به ۲ ≈ {fmt_price(lv["target"])}. توصیه‌ی مالی نیست.</p></div>'
    )


def chart_block(df, interval, key, mode="bull"):
    with st.expander("نمودار کندلی و جزئیات امتیاز ارز"):
        if df.empty:
            st.caption("ارزی برای نمایش نیست.")
            return
        sym = st.selectbox("ارز", list(df["symbol"]), format_func=lambda s: s[:-4], key=f"sym_{key}")
        row = df[df["symbol"] == sym].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RSI", f"{row['rsi']:.1f}")
        c2.metric("نسبت حجم", f"{row['vol_ratio']:.2f}x")
        c3.metric("امتیاز خرید", int(row["score"]))
        c4.metric("امتیاز نزولی", int(row["bear_score"]))
        if mode == "bull" and isinstance(row.get("score_detail"), dict):
            st.markdown(breakdown_html(row), unsafe_allow_html=True)
        try:
            st.plotly_chart(make_chart(sym, interval), use_container_width=True, key=f"plot_{key}")
        except Exception as e:  # noqa: BLE001
            st.error(f"گرفتن نمودار ممکن نشد: {e}")
        if row["signals"]:
            st.markdown(f'<div class="tags">{tags_html(str(row["signals"]).split("، "), "g")}</div>', unsafe_allow_html=True)
        if row["bear_signals"]:
            st.markdown(f'<div class="tags" style="margin-top:6px">{tags_html(str(row["bear_signals"]).split("، "), "r")}</div>', unsafe_allow_html=True)


def overlay_chart(template, rows):
    """مسیر استخراج‌شده از عکس در کنار شکل ۳ ارز شبیه‌تر."""
    fig = go.Figure()
    xs = np.linspace(0, 1, 40)
    fig.add_trace(go.Scatter(x=xs, y=_norm01(_resample(template, 40)), name="عکس شما",
                             line=dict(color="#ffffff", width=3, dash="dash")))
    palette = [GREEN, "#38bdf8", "#fbbf24"]
    for (_, r), col in zip(rows.iterrows(), palette):
        w = int(r["sim_window"]) or 60
        fig.add_trace(go.Scatter(x=xs, y=_norm01(_resample(r["closes"][-w:], 40)),
                                 name=f"{r['symbol'][:-4]} ({r['similarity']:.0f}%)", line=dict(color=col, width=2)))
    fig.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.15, x=0), font=dict(family="VazirLocal, Tahoma, sans-serif"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# --------------------------------------------------------------------- UI ---
st.markdown(
    """
    <div class="hero">
      <span class="badge"><span class="dot"></span> داده‌ی زنده از بایننس</span>
      <h1>اسکنر فرصت‌های بازار کریپتو</h1>
      <p>۱۰۰ ارز برتر رو با اندیکاتورها، الگوهای کندلی و الگوهای نموداری اسکن می‌کنه. سیگنال‌های خرید و نزولی رو جدا می‌بینی و با چت یا عکس چارت می‌تونی الگوی دلخواهت رو پیدا کنی.</p>
    </div>
    <div class="disclaimer">این برنامه صرفاً آموزشی است و توصیه‌ی مالی نیست. فقط داده‌ی عمومی بایننس را می‌خواند و هیچ معامله‌ای انجام نمی‌دهد. تشخیص الگوها تقریبی است.</div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("تنظیمات")
    interval = st.selectbox("بازه‌ی زمانی کندل‌ها", list(TIMEFRAMES), index=0)
    ranking_label = st.radio("انتخاب ۱۰۰ ارز بر اساس", ["حجم معاملات", "ارزش بازار (کوین‌گکو)"])
    ranking = "mcap" if ranking_label.startswith("ارزش") else "volume"
    with st.expander("هوش مصنوعی"):
        model = st.text_input("مدل OpenRouter", value=default_model(), help="برای تحلیل عکس، مدل‌های بینایی‌دار مثل Gemini یا GPT-4o یا Claude بهتر جواب می‌دن.")
    if st.button("به‌روزرسانی داده"):
        st.cache_data.clear()

try:
    with st.spinner("در حال گرفتن داده‌ی ۱۰۰ ارز برتر از بایننس... (بار اول ۳۰ تا ۶۰ ثانیه طول می‌کشه)"):
        table, rank_note = build_table(interval, ranking)
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

if table.empty:
    st.error("داده‌ای دریافت نشد. چند دقیقه بعد دوباره امتحان کن.")
    st.stop()
st.sidebar.caption(rank_note)

best = table.sort_values("score", ascending=False).iloc[0]
m1, m2, m3, m4 = st.columns(4)
m1.metric("ارز اسکن‌شده", len(table))
m2.metric("فرصت خرید (۵۰+)", int((table["score"] >= 50).sum()))
m3.metric("ریسک بالا (۵۰+)", int((table["bear_score"] >= 50).sum()))
m4.metric("قوی‌ترین خرید", f"{best['symbol'][:-4]} · {int(best['score'])}")
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["فرصت‌های خرید", "ریسک و اشباع", "اسکن با چت", "اسکن با عکس"])


def ranked_view(mode):
    score_col = "bear_score" if mode == "bear" else "score"
    c1, c2 = st.columns([2, 1])
    min_score = c1.slider("حداقل امتیاز", 0, 100, 30, key=f"min_{mode}")
    sorts = {"امتیاز": score_col, "تغییر ۲۴ساعته": "change_24h", "RSI": "rsi", "نسبت حجم": "vol_ratio"}
    label = c2.selectbox("مرتب‌سازی", list(sorts), key=f"sort_{mode}")
    col = sorts[label]
    view = table[table[score_col] >= min_score]
    if mode == "bear":
        kind = st.radio("نوع ریسک", ["همه", "اشباع خرید (ریسک اصلاح)", "ضعف و ریزش"], horizontal=True, key="risk_kind")
        if kind != "همه":
            view = view[view["risk_type"] == kind]
    view = view.sort_values(col, ascending=(col == "rsi" and mode == "bull"))
    show_table(view, mode)
    csv_button(view, f"{mode}_signals_{interval}.csv", f"csv_{mode}")
    chart_block(view, interval, mode, mode)


with tab1:
    st.subheader("بالاترین امتیازهای خرید")
    ranked_view("bull")
    with st.expander("امتیاز چطوری حساب می‌شه؟"):
        st.markdown(
            "امتیاز خرید از **۵ دسته** ساخته می‌شه و هر دسته سقف داره، پس برای امتیاز بالا چند نوع تأیید باید هم‌زمان باشه:\n\n"
            "- **مومنتوم (تا ۲۵):** RSI پایین یا در حال برگشت، RSI سالم و صعودی، کراس صعودی MACD یا هیستوگرام مثبت و رو به رشد\n"
            "- **روند (تا ۲۵):** قیمت > SMA20 > SMA50، تقاطع طلایی، قدرت روند ADX بالای ۲۵ با جهت صعودی\n"
            "- **حجم و پول (تا ۲۰):** حجم ۲ برابر (یا ۱.۵ برابر) با کندل سبز، OBV صعودی (ورود پول)\n"
            "- **الگو (تا ۲۰):** شکست سقف ۲۰ کندل (با تأیید حجم امتیاز بیشتر)، انگالفینگ، چکش، الگوهای نموداری صعودی\n"
            "- **موقعیت قیمت (تا ۱۰):** نزدیک کف ۳۰ کندل، زیر باند بولینجر، قوی‌تر از بیت‌کوین در ۲۰ کندل اخیر\n\n"
            "**جریمه‌ها:** خلاف روند اصلی (۱۵-)، RSI اشباع خرید (۸- تا ۱۵-)، قیمت خیلی دور از میانگین (۱۰-)، "
            "نقدشوندگی پایین (۱۰-)، الگوی نزولی هم‌زمان (۱۰-).\n\n"
            "درجه‌ها: ۸۰+ قوی، ۶۰+ خوب، ۴۰+ متوسط. در بازار ریزشی، امتیاز ۸۰+ کم پیدا می‌شه و این طبیعیه."
        )

with tab2:
    st.subheader("ارزهای پرریسک")
    st.caption(
        "دو نوع ارز اینجا هست و با هم فرق دارن: «اشباع خرید» یعنی ارز خیلی بالا رفته و ریسک اصلاح داره ولی هنوز روندش صعودیه؛ "
        "«ضعف و ریزش» یعنی روند واقعاً نزولیه (زیر میانگین‌ها، شکست کف یا تقاطع مرگ). این‌ها پیش‌بینی ریزش نیستن، فقط هشدار ریسکن."
    )
    ranked_view("bear")
    with st.expander("امتیاز ریسک چطوری حساب می‌شه؟"):
        st.markdown(
            "- RSI بالای ۷۰: ۳۰ امتیاز (بالای ۶۰: ۱۰)\n- حجم ۲ برابر میانگین با کندل قرمز: ۲۵ امتیاز (۱.۵ برابر: ۱۰)\n"
            "- روند نزولی (قیمت زیر SMA20 و SMA20 زیر SMA50): ۱۵ امتیاز\n- تقاطع مرگ یا شکست کف ۲۰ کندل: ۲۰ امتیاز\n"
            "- انگالفینگ نزولی یا شوتینگ استار: ۱۰ امتیاز\n- بالای باند بالای بولینجر: ۱۰ امتیاز\n"
            "- هر الگوی نموداری نزولی (سقف دوقلو، سر و شانه، مثلث نزولی، گوه صعودی، پرچم نزولی): ۱۵ امتیاز"
        )

with tab3:
    st.subheader("به زبان خودت بگو دنبال چی بگردم")
    st.caption("مثال‌ها: «ارزهایی که RSI زیر ۳۰ دارن و حجمشون ۲ برابر شده» یا «ارزهایی که الگوی کف دوقلو ساختن»")
    q = st.text_area("درخواست تریدر", key="q_text")
    if st.button("اسکن کن", key="scan_text"):
        if not q.strip():
            st.warning("اول درخواستت رو بنویس.")
        else:
            try:
                with st.spinner("هوش مصنوعی درخواست رو تبدیل می‌کنه..."):
                    st.session_state["txt_spec"] = parse_text_request(q, model)
            except Exception as e:  # noqa: BLE001
                st.session_state.pop("txt_spec", None)
                st.error(str(e))
    spec = st.session_state.get("txt_spec")
    if spec:
        try:
            tf = spec["timeframe"] or interval
            data, _ = build_table(tf, ranking)
            st.success(spec["explanation"] or "اسکن انجام شد.")
            out = apply_spec(data, spec, "all")
            mode = "bear" if (spec["sort_by"] == "bear_score" or spec["direction"] == "bearish") else "bull"
            show_table(out, mode)
            csv_button(out, "chat_scan.csv", "csv_chat")
            chart_block(out, tf, "chat")
            with st.expander("دستور فنی ساخته‌شده"):
                st.json({k: v for k, v in spec.items() if k != "price_path"})
        except Exception as e:  # noqa: BLE001
            st.error(str(e))

DIRECTION_FA = {"bullish": ("صعودی", "g"), "bearish": ("نزولی", "r"), "neutral": ("خنثی", "a")}
TREND_FA = {"up": "روند: بالارونده", "down": "روند: پایین‌رونده", "sideways": "روند: خنثی"}
MODE_COMBO = "ترکیبی: شباهت شکل + الگوها (پیشنهادی)"
MODE_SHAPE = "فقط شباهت شکل مسیر قیمت"
MODE_RULES = "فقط الگوها و شرط‌های عددی"


def render_image_results(spec, mode_label):
    if not spec["is_chart"]:
        st.error("به نظر نمی‌رسه این عکس یک چارت قیمت باشه. یک اسکرین‌شات واضح از نمودار بفرست.")
        return

    dlabel, dcls = DIRECTION_FA[spec["direction"]]
    chips = tags_html([f"جهت: {dlabel}"], dcls)
    if spec["trend"]:
        chips += tags_html([TREND_FA[spec["trend"]]])
    if spec["patterns"]:
        chips += tags_html([PATTERN_LABELS[p] for p in spec["patterns"]], "g")
    if spec["confidence"] is not None:
        conf = int(spec["confidence"] * 100)
        chips += tags_html([f"اطمینان هوش مصنوعی: {conf}٪"], "g" if conf >= 70 else "a" if conf >= 40 else "r")
    st.markdown(
        f'<div class="card"><p>{_html.escape(spec["explanation"] or "عکس بررسی شد.")}</p><div class="tags">{chips}</div></div>',
        unsafe_allow_html=True,
    )
    if spec["unsupported"]:
        st.warning(f"بخش‌های غیرقابل‌اسکن: {spec['unsupported']}")
    if spec["confidence"] is not None and spec["confidence"] < 0.4:
        st.warning("هوش مصنوعی از تشخیصش مطمئن نیست. یک عکس واضح‌تر یا مدل قوی‌تر امتحان کن.")

    tf_default = spec["timeframe"] or interval
    c1, c2 = st.columns(2)
    tf = c1.selectbox("بازه‌ی اسکن", list(TIMEFRAMES), index=list(TIMEFRAMES).index(tf_default), key="img_tf")
    path = spec["price_path"]
    use_shape = mode_label != MODE_RULES
    if use_shape and not path:
        st.warning("مسیر قیمت از عکس استخراج نشد؛ فقط الگوها و شرط‌ها استفاده می‌شن.")
        use_shape = False
    min_sim = c2.slider("حداقل شباهت (٪)", 30, 95, 70, key="img_minsim") if use_shape else 0

    with st.spinner("در حال اسکن..."):
        data, _ = build_table(tf, ranking)

    mode = "bear" if spec["direction"] == "bearish" else "bull"
    pats = spec["patterns"]
    if mode_label == MODE_RULES:
        if not spec["conditions"] and not pats:
            st.info("هیچ شرط یا الگوی قابل‌اسکنی از عکس استخراج نشد. حالت «شباهت شکل» رو امتحان کن.")
        out = apply_spec(data, spec, "any")
    else:
        out = apply_spec(data, spec, use_patterns=False)  # فقط شرط‌های عددی به‌عنوان فیلتر
        out = add_similarity(out, path, spec["candles_visible"]) if use_shape else out
        if pats and not out.empty:
            hit_cols = [p for p in pats if p in out.columns]
            out["img_hits"] = out.apply(lambda r: "، ".join(PATTERN_LABELS[p] for p in hit_cols if r[p]), axis=1)
        else:
            out["img_hits"] = ""
        if use_shape:
            hit = (out["img_hits"] != "") & (out["similarity"] >= 45)
            bonus = hit.astype(int) * 8 if mode_label == MODE_COMBO else 0
            out["rank"] = out["similarity"] + bonus
            out = out[out["rank"] >= min_sim].sort_values("rank", ascending=False)
        else:
            out = out[out["img_hits"] != ""]

    out = out.head(30)
    show_table(out, mode)
    csv_button(out, "image_scan.csv", "csv_img")
    if use_shape and not out.empty:
        st.caption("خط سفید: شکل استخراج‌شده از عکس تو. خطوط رنگی: ۳ ارز شبیه‌تر (بازه‌ی منطبق روی کندل‌های اخیر).")
        st.plotly_chart(overlay_chart(path, out.head(3)), use_container_width=True, key="overlay")
    chart_block(out, tf, "img")
    with st.expander("دستور فنی ساخته‌شده"):
        st.json({k: v for k, v in spec.items() if k != "price_path"})
        if path:
            st.caption("مسیر قیمت استخراج‌شده (۰ تا ۱۰۰):")
            st.line_chart(path, height=160)


with tab4:
    st.subheader("عکس چارت یا الگو رو آپلود کن")
    st.caption("هوش مصنوعی مسیر قیمت و الگوی نموداری عکس رو می‌خونه، بعد ۱۰۰ ارز رو هم از نظر شباهت شکل و هم از نظر الگوها و شرط‌ها می‌سنجه. اسکرین‌شات واضح و بدون ابزار و خط اضافی بهترین نتیجه رو می‌ده.")
    img = st.file_uploader("عکس", type=["png", "jpg", "jpeg", "webp"], key="img_up")
    note = st.text_input("توضیح اضافه (اختیاری)", key="img_note", help="مثلاً: «دنبال کف دوقلو روی ۴ ساعته‌ام» یا «RSI باید زیر ۳۵ باشه»")
    mode_label = st.radio("نوع اسکن", [MODE_COMBO, MODE_SHAPE, MODE_RULES], horizontal=True, key="img_mode")
    if img is not None:
        st.image(img, width=420)
    if st.button("تحلیل و اسکن", key="scan_img"):
        if img is None:
            st.warning("اول یک عکس آپلود کن.")
        else:
            try:
                with st.spinner("هوش مصنوعی عکس رو بررسی می‌کنه..."):
                    st.session_state["img_spec"] = analyze_chart_image(img.getvalue(), note, model)
            except Exception as e:  # noqa: BLE001
                st.session_state.pop("img_spec", None)
                st.error(str(e))
    if st.session_state.get("img_spec"):
        try:
            render_image_results(st.session_state["img_spec"], mode_label)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
