"""موتور داده و تحلیل: بایننس، اندیکاتورها، الگوها، امتیازدهی و شباهت شکل."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ---------------------------------------------------------------- Binance ---
BASE_URLS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://api-gcp.binance.com",
]
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "USDE", "BUSD", "AEUR", "XUSD", "USD1", "PYUSD", "UST", "USDS", "BFUSD"}
WRAPPED = {"WBTC", "WBETH", "WEETH", "STETH", "WSTETH", "BTCB", "CBBTC", "BNSOL", "RETH"}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")

_session = requests.Session()


def api_get(path, params=None):
    last_err = None
    for base in BASE_URLS:
        try:
            r = _session.get(base + path, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
            last_err = f"{base} -> HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{base} -> {e}"
    raise RuntimeError(f"اتصال به بایننس ممکن نشد. آخرین خطا: {last_err}")


@st.cache_data(ttl=300, show_spinner=False)
def binance_tickers():
    return api_get("/api/v3/ticker/24hr")


@st.cache_data(ttl=1800, show_spinner=False)
def coingecko_order():
    """نماد -> رتبه بر اساس ارزش بازار (۲۵۰ ارز اول کوین‌گکو)."""
    r = requests.get(
        "https://api.coingecko.com/api/v3/coins/markets",
        params={"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": 1},
        timeout=15,
    )
    r.raise_for_status()
    order = {}
    for i, c in enumerate(r.json()):
        order.setdefault(str(c["symbol"]).upper(), i)
    return order


def _is_leveraged(base, all_bases):
    for suf in LEVERAGED_SUFFIXES:
        if base.endswith(suf):
            root = base[: -len(suf)]
            if len(root) >= 3 and root in all_bases:
                return True
    return False


def top_symbols(n=100, ranking="volume"):
    """برمی‌گردونه (جدول، پیام). ranking: volume یا mcap."""
    tickers = binance_tickers()
    all_bases = {t["symbol"][:-4] for t in tickers if t["symbol"].endswith("USDT")}
    rows = []
    for t in tickers:
        s = t["symbol"]
        if not s.endswith("USDT"):
            continue
        base = s[:-4]
        if base in STABLES or base in WRAPPED or _is_leveraged(base, all_bases):
            continue
        qv = float(t["quoteVolume"])
        if qv <= 0:
            continue
        rows.append(
            {
                "symbol": s,
                "price": float(t["lastPrice"]),
                "change_24h": float(t["priceChangePercent"]),
                "quote_volume": qv,
            }
        )
    df = pd.DataFrame(rows).sort_values("quote_volume", ascending=False).reset_index(drop=True)
    note = "رتبه‌بندی بر اساس حجم معاملات ۲۴ ساعته در بایننس"

    if ranking == "mcap":
        try:
            order = coingecko_order()
            ranked = df.copy()
            ranked["rank"] = ranked["symbol"].str[:-4].map(order)
            ranked = ranked.dropna(subset=["rank"]).sort_values("rank")
            if len(ranked) < min(n, 60):
                raise RuntimeError("تعداد ارزهای مشترک کم بود")
            df = ranked.drop(columns=["rank"])
            note = "رتبه‌بندی بر اساس ارزش بازار (کوین‌گکو)"
        except Exception:  # noqa: BLE001
            note = "کوین‌گکو در دسترس نبود؛ رتبه‌بندی بر اساس حجم معاملات انجام شد"

    return df.head(n).reset_index(drop=True), note


def fetch_klines(symbol, interval, limit=200):
    data = api_get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": limit})
    df = pd.DataFrame(
        data,
        columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "ig"],
    )
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["time"] = pd.to_datetime(df["t"], unit="ms")
    return df.iloc[:-1].reset_index(drop=True)  # کندل آخر هنوز بسته نشده


@st.cache_data(ttl=300, show_spinner=False)
def chart_klines(symbol, interval):
    return fetch_klines(symbol, interval, limit=300)


# -------------------------------------------------------------- Indicators ---
def add_indicators(df):
    d = df.copy()
    c = d["close"]
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - 100 / (1 + rs)
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    sd = c.rolling(20).std()
    d["bb_up"] = d["sma20"] + 2 * sd
    d["bb_lo"] = d["sma20"] - 2 * sd
    pc = c.shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return d


# ---------------------------------------------------------------- Patterns ---
BULL_PATTERNS = {
    "bullish_engulfing": "انگالفینگ صعودی",
    "hammer": "چکش",
    "golden_cross": "تقاطع طلایی",
    "breakout_20": "شکست سقف ۲۰ کندل",
    "double_bottom": "کف دوقلو",
    "inverse_head_shoulders": "سر و شانه معکوس",
    "ascending_triangle": "مثلث صعودی",
    "falling_wedge": "گوه نزولی (برگشت صعودی)",
    "bull_flag": "پرچم صعودی",
}
BEAR_PATTERNS = {
    "bearish_engulfing": "انگالفینگ نزولی",
    "shooting_star": "شوتینگ استار",
    "death_cross": "تقاطع مرگ",
    "breakdown_20": "شکست کف ۲۰ کندل",
    "double_top": "سقف دوقلو",
    "head_shoulders": "سر و شانه",
    "descending_triangle": "مثلث نزولی",
    "rising_wedge": "گوه صعودی (برگشت نزولی)",
    "bear_flag": "پرچم نزولی",
}
NEUTRAL_PATTERNS = {
    "symmetrical_triangle": "مثلث متقارن",
    "sma20_above_sma50": "SMA20 بالاتر از SMA50",
}
PATTERN_LABELS = {**BULL_PATTERNS, **BEAR_PATTERNS, **NEUTRAL_PATTERNS}
PATTERNS = list(PATTERN_LABELS)
CHART_PATTERN_KEYS = [
    "double_bottom", "double_top", "head_shoulders", "inverse_head_shoulders",
    "ascending_triangle", "descending_triangle", "symmetrical_triangle",
    "rising_wedge", "falling_wedge", "bull_flag", "bear_flag",
]

FIELDS = [
    "rsi", "vol_ratio", "change_24h", "price_vs_sma20", "price_vs_sma50",
    "dist_high_30", "dist_low_30", "bb_pos", "atr_pct", "score", "bear_score",
]
OPS = [">", "<", ">=", "<=", "=="]


def _pivots(x, k, kind):
    out = []
    for i in range(k, len(x) - k):
        w = x[i - k : i + k + 1]
        if kind == "high" and x[i] == w.max() and int(np.argmax(w)) == k:
            out.append(i)
        elif kind == "low" and x[i] == w.min() and int(np.argmin(w)) == k:
            out.append(i)
    return out


def _line_change(idx, vals):
    """درصد تغییر خط رگرسیون روی پیوت‌ها، از اولین تا آخرین پیوت."""
    if len(idx) < 2:
        return 0.0
    x = np.array(idx, dtype=float)
    y = vals[idx]
    slope, icpt = np.polyfit(x, y, 1)
    y0, y1 = slope * x[0] + icpt, slope * x[-1] + icpt
    return float((y1 / y0 - 1) * 100) if y0 > 0 else 0.0


def detect_patterns(h, l, c, atr_pct):
    """تشخیص تقریبی الگوهای نموداری روی ۹۰ کندل آخر (بر پایه‌ی پیوت‌ها)."""
    out = {k: False for k in CHART_PATTERN_KEYS}
    n = len(c)
    lo = max(0, n - 90)
    H, L, C = h[lo:], l[lo:], c[lo:]
    m = len(C)
    if m < 30:
        return out
    last = C[-1]
    ph, pl = _pivots(H, 3, "high"), _pivots(L, 3, "low")

    # کف / سقف دوقلو
    if len(pl) >= 2:
        a, b = pl[-2], pl[-1]
        va, vb = L[a], L[b]
        if b - a >= 8 and abs(va - vb) / min(va, vb) <= 0.03 and m - 1 - b <= 30:
            peak = H[a : b + 1].max()
            if peak / max(va, vb) - 1 >= 0.04 and last > vb * 1.01:
                out["double_bottom"] = True
    if len(ph) >= 2:
        a, b = ph[-2], ph[-1]
        va, vb = H[a], H[b]
        if b - a >= 8 and abs(va - vb) / max(va, vb) <= 0.03 and m - 1 - b <= 30:
            trough = L[a : b + 1].min()
            if min(va, vb) / trough - 1 >= 0.04 and last < vb * 0.99:
                out["double_top"] = True

    # سر و شانه و حالت معکوس
    if len(ph) >= 3:
        a, b, d = ph[-3:]
        ha, hb, hc = H[a], H[b], H[d]
        if (hb > max(ha, hc) * 1.03 and abs(ha - hc) / max(ha, hc) <= 0.06
                and b - a >= 4 and d - b >= 4 and m - 1 - d <= 25 and last < hc * 0.99):
            out["head_shoulders"] = True
    if len(pl) >= 3:
        a, b, d = pl[-3:]
        la, lb, lc = L[a], L[b], L[d]
        if (lb < min(la, lc) * 0.97 and abs(la - lc) / max(la, lc) <= 0.06
                and b - a >= 4 and d - b >= 4 and m - 1 - d <= 25 and last > lc * 1.01):
            out["inverse_head_shoulders"] = True

    # مثلث‌ها و گوه‌ها
    rh = [i for i in ph if i >= m - 60][-4:]
    rl = [i for i in pl if i >= m - 60][-4:]
    if len(rh) >= 3 and len(rl) >= 3 and max(rh[-1], rl[-1]) >= m - 20:
        sh, sl = _line_change(rh, H), _line_change(rl, L)
        flat = lambda x: abs(x) < 2.5  # noqa: E731
        if flat(sh) and sl >= 4:
            out["ascending_triangle"] = True
        elif flat(sl) and sh <= -4:
            out["descending_triangle"] = True
        elif sh <= -3 and sl >= 3:
            out["symmetrical_triangle"] = True
        elif sh >= 3 and sl >= 3 and sl >= sh + 3 and sl > sh * 1.2:
            out["rising_wedge"] = True
        elif sh <= -3 and sl <= -3 and sh <= sl - 3 and sh < sl * 1.2:
            out["falling_wedge"] = True

    # پرچم‌ها: یک حرکت تند (دکل) و بعد یک اصلاح کوچک
    thr = max(0.06, 3 * atr_pct / 100)
    for k in range(5, 13):
        if m < k + 12:
            break
        start, end = C[-k - 11], C[-k - 1]
        pole = end / start - 1
        seg_h, seg_l = H[-k:].max(), L[-k:].min()
        if pole >= thr:
            pullback = (seg_h - seg_l) / seg_h
            if 0.01 <= pullback <= 0.6 * pole and last <= C[-k] * 1.02 and last > end - 0.6 * (end - start):
                out["bull_flag"] = True
                break
        elif pole <= -thr:
            bounce = (seg_h - seg_l) / seg_l
            if 0.01 <= bounce <= 0.6 * abs(pole) and last >= C[-k] * 0.98 and last < end + 0.6 * (start - end):
                out["bear_flag"] = True
                break
    return out


# ------------------------------------------------------------ Analysis/score ---
def analyze(df):
    if len(df) < 60:
        return None
    d = add_indicators(df)
    last, prev = d.iloc[-1], d.iloc[-2]
    c_last = float(last["close"])
    h, l, c = d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy()

    vol_mean = float(d["volume"].iloc[-21:-1].mean())
    vol_ratio = float(last["volume"] / vol_mean) if vol_mean > 0 else 1.0
    band = float(last["bb_up"] - last["bb_lo"])
    bb_pos = float((c_last - last["bb_lo"]) / band) if band > 0 else 0.5
    atr_pct = float(last["atr"] / c_last * 100)

    body = abs(c_last - last["open"])
    lower_wick = min(last["open"], c_last) - last["low"]
    upper_wick = last["high"] - max(last["open"], c_last)
    below20 = c_last < last["sma20"]

    res = {
        "rsi": float(last["rsi"]),
        "vol_ratio": vol_ratio,
        "atr_pct": atr_pct,
        "price_vs_sma20": float((c_last / last["sma20"] - 1) * 100),
        "price_vs_sma50": float((c_last / last["sma50"] - 1) * 100),
        "dist_high_30": float((c_last / h[-30:].max() - 1) * 100),
        "dist_low_30": float((c_last / l[-30:].min() - 1) * 100),
        "bb_pos": bb_pos,
        "last_green": bool(c_last > last["open"]),
        "last_red": bool(c_last < last["open"]),
        "sma20_above_sma50": bool(last["sma20"] > last["sma50"]),
        "bullish_engulfing": bool(prev["close"] < prev["open"] and c_last > last["open"]
                                   and last["open"] <= prev["close"] and c_last >= prev["open"]),
        "bearish_engulfing": bool(prev["close"] > prev["open"] and c_last < last["open"]
                                   and last["open"] >= prev["close"] and c_last <= prev["open"]),
        "hammer": bool(body > 0 and lower_wick >= 2 * body and upper_wick <= body and below20),
        "shooting_star": bool(body > 0 and upper_wick >= 2 * body and lower_wick <= body and not below20),
        "golden_cross": bool(prev["sma20"] <= prev["sma50"] and last["sma20"] > last["sma50"]),
        "death_cross": bool(prev["sma20"] >= prev["sma50"] and last["sma20"] < last["sma50"]),
        "breakout_20": bool(c_last > h[-21:-1].max()),
        "breakdown_20": bool(c_last < l[-21:-1].min()),
        "closes": [float(x) for x in c[-120:]],
    }
    res.update(detect_patterns(h, l, c, atr_pct))
    return res


def score_bull(r):
    s, reasons = 0, []
    if r["rsi"] < 30:
        s += 30; reasons.append("RSI اشباع فروش")
    elif r["rsi"] < 40:
        s += 10; reasons.append("RSI پایین")
    if r["vol_ratio"] >= 2 and r["last_green"]:
        s += 25; reasons.append("حجم ۲ برابر با کندل سبز")
    elif r["vol_ratio"] >= 1.5 and r["last_green"]:
        s += 10; reasons.append("حجم بالا با کندل سبز")
    if r["price_vs_sma20"] > 0 and r["sma20_above_sma50"]:
        s += 15; reasons.append("روند صعودی")
    if r["bb_pos"] < 0:
        s += 10; reasons.append("زیر باند بولینجر")
    for key, pts in [("golden_cross", 20), ("breakout_20", 20), ("bullish_engulfing", 10), ("hammer", 10)]:
        if r[key]:
            s += pts; reasons.append(BULL_PATTERNS[key])
    for key in ["double_bottom", "inverse_head_shoulders", "ascending_triangle", "falling_wedge", "bull_flag"]:
        if r[key]:
            s += 15; reasons.append(BULL_PATTERNS[key])
    return min(s, 100), "، ".join(reasons)


def score_bear(r):
    s, reasons = 0, []
    if r["rsi"] > 70:
        s += 30; reasons.append("RSI اشباع خرید")
    elif r["rsi"] > 60:
        s += 10; reasons.append("RSI بالا")
    if r["vol_ratio"] >= 2 and r["last_red"]:
        s += 25; reasons.append("حجم ۲ برابر با کندل قرمز")
    elif r["vol_ratio"] >= 1.5 and r["last_red"]:
        s += 10; reasons.append("حجم بالا با کندل قرمز")
    if r["price_vs_sma20"] < 0 and not r["sma20_above_sma50"]:
        s += 15; reasons.append("روند نزولی")
    if r["bb_pos"] > 1:
        s += 10; reasons.append("بالای باند بولینجر")
    for key, pts in [("death_cross", 20), ("breakdown_20", 20), ("bearish_engulfing", 10), ("shooting_star", 10)]:
        if r[key]:
            s += pts; reasons.append(BEAR_PATTERNS[key])
    for key in ["double_top", "head_shoulders", "descending_triangle", "rising_wedge", "bear_flag"]:
        if r[key]:
            s += 15; reasons.append(BEAR_PATTERNS[key])
    return min(s, 100), "، ".join(reasons)


@st.cache_data(ttl=300, show_spinner=False)
def build_table(interval, ranking="volume", n=100):
    top, note = top_symbols(n, ranking)

    def work(sym):
        try:
            return analyze(fetch_klines(sym, interval))
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(work, top["symbol"]))

    rows = []
    for (_, t), res in zip(top.iterrows(), results):
        if res is None:
            continue
        row = {**t.to_dict(), **res}
        row["score"], row["signals"] = score_bull(row)
        row["bear_score"], row["bear_signals"] = score_bear(row)
        rows.append(row)
    return pd.DataFrame(rows), note


# ------------------------------------------------------------ Spec / filters ---
def apply_spec(df, spec, patterns_mode="all", use_patterns=True):
    out = df.copy()
    for cnd in spec.get("conditions", []):
        f, op, val = cnd.get("field"), cnd.get("op"), cnd.get("value")
        if f not in FIELDS or op not in OPS or not isinstance(val, (int, float)):
            continue
        col = out[f]
        mask = {">": col > val, "<": col < val, ">=": col >= val, "<=": col <= val, "==": col == val}[op]
        out = out[mask]
    pats = [p for p in spec.get("patterns", []) if p in PATTERNS]
    if use_patterns and pats:
        out = out[out[pats].any(axis=1) if patterns_mode == "any" else out[pats].all(axis=1)]
    sort_by = spec.get("sort_by") if spec.get("sort_by") in FIELDS else "score"
    return out.sort_values(sort_by, ascending=(sort_by == "rsi"))


# --------------------------------------------------------- Shape similarity ---
SHAPE_POINTS = 40
DEFAULT_WINDOWS = (30, 45, 60, 90, 120)


def _resample(x, n):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.zeros(n)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def _norm01(x):
    mn, mx = float(np.min(x)), float(np.max(x))
    return (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)


def _prep_shape(x):
    """نمونه‌برداری، حذف قله‌های ناگهانی (تا بقیه‌ی شکل صاف نشه) و نرمال‌سازی."""
    x = _resample(x, SHAPE_POINTS)
    lo, hi = np.percentile(x, [4, 96])
    if hi > lo:
        x = np.clip(x, lo, hi)
    # هموارسازی ملایم برای نادیده‌گرفتن نویز کوچک
    k = np.array([0.25, 0.5, 0.25])
    x = np.convolve(np.pad(x, 1, mode="edge"), k, mode="valid")
    return _norm01(x)


def shape_similarity(template, closes, windows):
    t = _prep_shape(template)
    arr = np.asarray(closes, dtype=float)
    best, best_w = 0.0, 0
    if np.std(t) == 0:
        return 0.0, 0
    for w in windows:
        if w < 10 or len(arr) < w:
            continue
        s = _prep_shape(arr[-w:])
        if np.std(s) == 0:
            continue
        corr = float(np.corrcoef(t, s)[0, 1])
        rmse = float(np.sqrt(np.mean((t - s) ** 2)))
        sim = 0.5 * max(corr, 0.0) ** 1.5 + 0.5 * max(0.0, 1 - rmse * 3)
        if sim > best:
            best, best_w = sim, w
    return best * 100, best_w


def windows_for(candles_visible=None):
    ws = set(DEFAULT_WINDOWS)
    if isinstance(candles_visible, (int, float)) and 15 <= candles_visible <= 120:
        cv = int(candles_visible)
        ws |= {max(15, int(cv * 0.8)), cv, min(120, int(cv * 1.25))}
    return sorted(ws)


def add_similarity(df, template, candles_visible=None):
    ws = windows_for(candles_visible)
    sims, wins = [], []
    for closes in df["closes"]:
        s, w = shape_similarity(template, closes, ws)
        sims.append(round(s, 1))
        wins.append(w)
    out = df.copy()
    out["similarity"] = sims
    out["sim_window"] = wins
    return out
