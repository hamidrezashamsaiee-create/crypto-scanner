"""هشدار تلگرام: ارزهایی که امتیاز خریدشون از آستانه بیشتر شده رو می‌فرسته.

این فایل روی GitHub Actions اجرا می‌شه (فایل .github/workflows/alerts.yml)، نه داخل خود سایت.
چون اندیکاتورها فقط با بسته شدن کندل عوض می‌شن، اجرا درست بعد از بسته شدن کندل‌ها
هر ارز رو حداکثر یک بار برای هر کندل گزارش می‌کنه و نیازی به ذخیره‌ی سابقه نیست.
"""
import datetime as dt
import html
import os
import sys

import requests

from engine import build_table, explain_bull, fmt_price, grade, levels

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")
THRESHOLD = float(os.environ.get("SCORE_THRESHOLD", "80"))
RANKING = os.environ.get("RANKING", "volume")
TEST = os.environ.get("TEST_MODE") == "1"
MANUAL = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
INTERVALS = [x.strip() for x in os.environ.get("INTERVALS", "1d,4h").split(",") if x.strip()]
MAX_COINS = 8


def send(text):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        json={"chat_id": CHAT, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True},
        timeout=20,
    )
    if r.status_code != 200:
        raise RuntimeError(f"خطای تلگرام ({r.status_code}): {r.text[:200]}")


def due(interval):
    """کندل روزانه ساعت ۰۰:۰۰ UTC بسته می‌شه؛ پس ۱d فقط در اجرای اون ساعت (با کمی تأخیر مجاز) بررسی می‌شه."""
    if MANUAL or TEST:
        return True
    return interval != "1d" or dt.datetime.now(dt.timezone.utc).hour < 2


def coin_text(r, interval):
    base = r["symbol"][:-4]
    lv = levels(r)
    lines = [
        f"<b>{html.escape(base)}</b>  امتیاز <b>{int(r['score'])}/100</b> ({grade(int(r['score']))})",
        f"قیمت {fmt_price(r['price'])} | RSI {r['rsi']:.0f} | حجم {r['vol_ratio']:.1f}x | ۲۴ساعته {r['change_24h']:+.1f}%",
        f"دلایل: {html.escape(r['signals'])}" if r["signals"] else "",
        f"هشدار: {html.escape(r['warnings'])}" if r["warnings"] else "",
        f"سطوح راهنما (آموزشی): حد ضرر ≈ {fmt_price(lv['stop'])} | هدف ≈ {fmt_price(lv['target'])}",
        f'<a href="https://www.binance.com/en/trade/{base}_USDT?type=spot">باز کردن در بایننس</a>',
    ]
    return "\n".join(x for x in lines if x)


def main():
    if not TOKEN or not CHAT:
        sys.exit("TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID باید تنظیم بشن.")
    for interval in INTERVALS:
        if not due(interval):
            print(f"{interval}: الان نوبتش نیست.")
            continue
        table, _ = build_table(interval, RANKING)
        if table.empty:
            print(f"{interval}: داده‌ای نبود.")
            continue
        picks = table[table["score"] >= THRESHOLD].sort_values("score", ascending=False)
        if TEST and picks.empty:
            picks = table.sort_values("score", ascending=False).head(3)
        if picks.empty:
            print(f"{interval}: هیچ ارزی امتیاز {THRESHOLD:.0f}+ نداشت.")
            continue

        title = "پیام تست" if TEST else f"فرصت خرید با امتیاز {THRESHOLD:.0f}+"
        header = f"<b>{title} | بازه {interval}</b>\n"
        footer = "\n\nاین پیام آموزشی است و توصیه‌ی مالی نیست."
        chunk, size = [], len(header)
        for _, r in picks.head(MAX_COINS).iterrows():
            t = coin_text(r, interval)
            if size + len(t) > 3500 and chunk:
                send(header + "\n\n".join(chunk))
                chunk, size = [], len(header)
            chunk.append(t)
            size += len(t) + 2
        send(header + "\n\n".join(chunk) + footer)
        print(f"{interval}: {len(picks)} ارز پیدا شد و پیام فرستاده شد.")


if __name__ == "__main__":
    main()
