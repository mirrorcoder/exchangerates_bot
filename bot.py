import asyncio
import os
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from typing import Dict, List, Tuple, Set, Optional

import aiosqlite
import httpx
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

from aiogram import Bot, Dispatcher
from aiogram.types import Message, BufferedInputFile
from aiogram.filters import Command

# =========================
# CONFIG
# =========================

BOT_TOKEN = os.environ["BOT_TOKEN"]
ADMIN_ID = int(os.environ["ADMIN_ID"])
CHANNEL_ID = os.environ["CHANNEL_ID"]  # "-100..." or "@channelusername"
EXR_API_KEY = os.environ["EXR_API_KEY"]

DB_PATH = os.environ.get("DB_PATH", "fxbot.sqlite3")
SCAN_EVERY_SECONDS = int(os.environ.get("SCAN_EVERY_SECONDS", "3600"))  # 1 hour
POST_SLEEP = float(os.environ.get("POST_SLEEP", "0.45"))               # anti-rate limit
MIN_POINTS_7D = int(os.environ.get("MIN_POINTS_7D", "10"))

BASE_URL = os.environ.get("EXR_BASE_URL", "https://api.exchangeratesapi.io/v1")
DEFAULT_ANCHOR_BASE = "EUR"  # anchor base for cross-rates

# =========================
# MODELS
# =========================

@dataclass(frozen=True)
class Pair:
    base: str
    quote: str

    @property
    def key(self) -> str:
        return f"{self.base}/{self.quote}"

    @property
    def base_u(self) -> str:
        return self.base.upper()

    @property
    def quote_u(self) -> str:
        return self.quote.upper()


# =========================
# DB
# =========================

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS pairs (
    base TEXT NOT NULL,
    quote TEXT NOT NULL,
    UNIQUE(base, quote)
);

CREATE TABLE IF NOT EXISTS ticks (
    ts INTEGER NOT NULL,           -- unix seconds
    base TEXT NOT NULL,
    quote TEXT NOT NULL,
    rate REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ticks_pair_ts ON ticks(base, quote, ts);
"""


async def db_init():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(CREATE_SQL)
        await db.commit()


async def db_add_pair(p: Pair):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR IGNORE INTO pairs(base, quote) VALUES(?, ?)",
            (p.base_u, p.quote_u),
        )
        await db.commit()


async def db_del_pair(p: Pair):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "DELETE FROM pairs WHERE base=? AND quote=?",
            (p.base_u, p.quote_u),
        )
        await db.commit()


async def db_list_pairs() -> List[Pair]:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT base, quote FROM pairs ORDER BY base, quote")
        rows = await cur.fetchall()
    return [Pair(r[0], r[1]) for r in rows]


async def db_insert_tick(ts: int, p: Pair, rate: float):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO ticks(ts, base, quote, rate) VALUES(?, ?, ?, ?)",
            (ts, p.base_u, p.quote_u, float(rate)),
        )
        await db.commit()


async def db_last_rate(p: Pair) -> Optional[float]:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT rate FROM ticks WHERE base=? AND quote=? ORDER BY ts DESC LIMIT 1",
            (p.base_u, p.quote_u),
        )
        row = await cur.fetchone()
    return float(row[0]) if row else None


async def db_count_points_since(p: Pair, since_ts: int) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT COUNT(*) FROM ticks WHERE base=? AND quote=? AND ts>=?",
            (p.base_u, p.quote_u, since_ts),
        )
        row = await cur.fetchone()
    return int(row[0]) if row else 0


async def db_series_7d(p: Pair) -> List[Tuple[datetime, float]]:
    since = int((datetime.now(timezone.utc) - timedelta(days=7)).timestamp())
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT ts, rate FROM ticks WHERE base=? AND quote=? AND ts>=? ORDER BY ts ASC",
            (p.base_u, p.quote_u, since),
        )
        rows = await cur.fetchall()

    pts = [(datetime.fromtimestamp(int(ts), tz=timezone.utc), float(rate)) for ts, rate in rows]
    if len(pts) <= 260:
        return pts

    step = max(1, len(pts) // 260)
    return pts[::step]


# =========================
# EXCHANGE RATES API
# =========================

async def fetch_latest_rates(symbols: Set[str]) -> Dict[str, float]:
    symbols = {s.upper() for s in symbols}
    symbols.add(DEFAULT_ANCHOR_BASE)
    symbols.add("USD")
    symbols.add("RUB")
    symbols.discard(DEFAULT_ANCHOR_BASE)

    params = {
        "access_key": EXR_API_KEY,
        "symbols": ",".join(sorted(symbols)),
    }
    url = f"{BASE_URL}/latest"

    async with httpx.AsyncClient(timeout=25) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()

    if not data.get("rates"):
        raise RuntimeError(f"Unexpected API response: {data}")

    rates = {k.upper(): float(v) for k, v in data["rates"].items()}
    rates[DEFAULT_ANCHOR_BASE] = 1.0
    return rates


def cross_rate(anchor_rates: Dict[str, float], base: str, quote: str) -> float:
    base = base.upper()
    quote = quote.upper()
    if base not in anchor_rates or quote not in anchor_rates:
        missing = [c for c in (base, quote) if c not in anchor_rates]
        raise KeyError(f"Missing currencies in rates: {missing}")
    return anchor_rates[quote] / anchor_rates[base]


async def fetch_timeseries_daily(base: str, quote: str, start: str, end: str) -> Dict[str, float]:
    base = base.upper()
    quote = quote.upper()

    params = {
        "access_key": EXR_API_KEY,
        "start_date": start,
        "end_date": end,
        "base": base,
        "symbols": quote,
    }

    candidates = ["timeframe", "timeseries"]

    async with httpx.AsyncClient(timeout=30) as client:
        last_err = None
        for ep in candidates:
            url = f"{BASE_URL}/{ep}"
            try:
                r = await client.get(url, params=params)
                data = r.json()

                if isinstance(data, dict) and data.get("success") is False and data.get("error"):
                    raise RuntimeError(data["error"])

                r.raise_for_status()

                rates = data.get("rates") or {}
                out: Dict[str, float] = {}
                for day, day_rates in rates.items():
                    if isinstance(day_rates, dict) and quote in day_rates:
                        out[day] = float(day_rates[quote])
                if out:
                    return out
            except Exception as e:
                last_err = e
                continue

        raise RuntimeError(f"timeseries/timeframe unavailable: {last_err}")


async def ensure_7d_history(p: Pair, min_points: int = MIN_POINTS_7D):
    now = datetime.now(timezone.utc)
    since_ts = int((now - timedelta(days=7)).timestamp())
    points = await db_count_points_since(p, since_ts)
    if points >= min_points:
        return

    start = (now - timedelta(days=7)).date().isoformat()
    end = now.date().isoformat()

    try:
        daily = await fetch_timeseries_daily(p.base_u, p.quote_u, start, end)
    except Exception:
        return

    for day_str, rate in sorted(daily.items()):
        day_dt = datetime.fromisoformat(day_str).replace(tzinfo=timezone.utc)
        ts = int(day_dt.replace(hour=12, minute=0, second=0, microsecond=0).timestamp())
        await db_insert_tick(ts, p, rate)


# =========================
# PRETTY CHART
# =========================

def _fmt_y(v: float, _pos=None) -> str:
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 100:
        return f"{v:,.2f}"
    if av >= 1:
        return f"{v:,.4f}"
    return f"{v:.6f}"


def make_chart_png(pair: Pair, series: List[Tuple[datetime, float]]) -> bytes:
    bg = "#0b1220"
    panel = "#0f1a2b"
    grid = "#ffffff"
    txt = "#e8eefc"
    subtxt = "#a9b6d3"
    accent = "#6ee7ff"
    accent2 = "#7c3aed"

    fig = plt.figure(figsize=(9.6, 5.0), dpi=180, facecolor=bg)
    ax = fig.add_axes([0.06, 0.18, 0.88, 0.72])
    ax.set_facecolor(panel)

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(colors=subtxt, labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_y))
    ax.grid(True, which="major", alpha=0.10, color=grid, linestyle="-")
    ax.grid(True, which="minor", alpha=0.06, color=grid, linestyle="-")

    if not series:
        ax.text(
            0.5, 0.5, f"{pair.key}\nno data yet",
            transform=ax.transAxes, ha="center", va="center",
            color=txt, fontsize=16, fontweight="bold"
        )
        buf = BytesIO()
        fig.savefig(buf, format="png", facecolor=bg)
        plt.close(fig)
        return buf.getvalue()

    xs = [dt for dt, _ in series]
    ys = [v for _, v in series]

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[0, 12]))

    y_min = min(ys)
    y_max = max(ys)
    first = ys[0]
    last = ys[-1]
    chg = last - first
    chg_pct = (chg / first * 100.0) if first != 0 else 0.0

    ax.plot(xs, ys, linewidth=7.0, alpha=0.06, color=accent)
    ax.plot(xs, ys, linewidth=4.2, alpha=0.14, color=accent)
    ax.plot(xs, ys, linewidth=2.3, alpha=0.98, color=accent)

    ax.fill_between(xs, ys, [y_min] * len(ys), alpha=0.12, color=accent2)

    min_i = ys.index(y_min)
    max_i = ys.index(y_max)
    ax.scatter([xs[min_i]], [y_min], s=18, color="#ff6b6b", zorder=5)
    ax.scatter([xs[max_i]], [y_max], s=18, color="#51cf66", zorder=5)

    ax.annotate(
        f"min {_fmt_y(y_min)}",
        (xs[min_i], y_min),
        textcoords="offset points",
        xytext=(8, -12),
        color=subtxt, fontsize=8
    )
    ax.annotate(
        f"max {_fmt_y(y_max)}",
        (xs[max_i], y_max),
        textcoords="offset points",
        xytext=(8, 10),
        color=subtxt, fontsize=8
    )

    ax.scatter([xs[-1]], [last], s=32, color=accent, zorder=6)
    ax.annotate(
        f"{_fmt_y(last)}",
        (xs[-1], last),
        textcoords="offset points",
        xytext=(10, 10),
        color=txt, fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.18", fc=bg, ec=accent, lw=1.0, alpha=0.95)
    )

    title = f"{pair.key}"
    period = "7d"
    direction = "▲" if chg >= 0 else "▼"
    chg_color = "#51cf66" if chg >= 0 else "#ff6b6b"
    subtitle = f"{period}  {direction} {_fmt_y(chg)}  ({chg_pct:+.2f}%)"

    fig.text(0.06, 0.93, title, color=txt, fontsize=16, fontweight="bold")
    fig.text(0.06, 0.90, subtitle, color=chg_color, fontsize=11, fontweight="bold")
    fig.text(0.94, 0.93, "UTC", color=subtxt, fontsize=9, ha="right")
    fig.text(0.94, 0.06, "FX BOT", color="#ffffff", alpha=0.05, fontsize=28, ha="right", fontweight="bold")

    pad = (y_max - y_min) * 0.08 if y_max != y_min else (abs(y_max) * 0.06 + 1e-9)
    ax.set_ylim(y_min - pad, y_max + pad)

    for label in ax.get_xticklabels():
        label.set_color(subtxt)
        label.set_fontsize(9)

    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    plt.close(fig)
    return buf.getvalue()


# =========================
# MESSAGE FORMATTING
# =========================

def nice(v: float) -> str:
    if not math.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 100:
        return f"{v:,.2f}"
    if av >= 1:
        return f"{v:,.4f}"
    return f"{v:.6f}"


def trend_badge(curr: float, prev: Optional[float]) -> str:
    if prev is None:
        return "⏺"
    if curr > prev:
        return "🟢 UP"
    if curr < prev:
        return "🔴 DOWN"
    return "⚪️ FLAT"


def fmt_delta(curr: float, prev: Optional[float]) -> Tuple[str, str]:
    if prev is None or prev == 0:
        return ("—", "—")
    d = curr - prev
    pct = (d / prev) * 100.0
    d_str = f"{d:+.6f}".rstrip("0").rstrip(".")
    p_str = f"{pct:+.3f}%"
    return (d_str, p_str)


def escape_code(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_caption(pair: Pair, now_str: str, rate: float, prev: Optional[float],
                  conv_100_usd: float, conv_1000_rub: float) -> str:
    d_abs, d_pct = fmt_delta(rate, prev)

    headline = f"<b>{pair.key}</b>  <i>{escape_code(trend_badge(rate, prev))}</i>"

    rate_line = f"💰 <b>{escape_code(nice(rate))}</b>  <i>({pair.base_u}→{pair.quote_u})</i>"
    time_line = f"🕒 <i>{escape_code(now_str)}</i>"

    if prev is None:
        delta_line = "Δ (1h): —"
    else:
        up = (rate - prev) >= 0
        col = "🟢" if up else "🔴"
        delta_line = f"Δ (1h): {col} <b>{escape_code(d_abs)}</b>  <b>({escape_code(d_pct)})</b>"

    conv_line_1 = f"• <b>100$</b> → <code>{escape_code(nice(conv_100_usd))}</code> {pair.quote_u}"
    conv_line_2 = f"• <b>1000₽</b> → <code>{escape_code(nice(conv_1000_rub))}</code> {pair.quote_u}"

    # Compact block
    block = (
        f"<code>"
        f"{pair.key:<10}  {nice(rate)}\n"
        f"Δ(1h): {d_abs:>10}  {d_pct:>9}\n"
        f"100$:  {nice(conv_100_usd):>10} {pair.quote_u}\n"
        f"1000₽: {nice(conv_1000_rub):>10} {pair.quote_u}"
        f"</code>"
    )

    return (
        f"{headline}\n"
        f"{time_line}\n\n"
        f"{rate_line}\n"
        f"{delta_line}\n\n"
        f"🔁 <b>Конверсия в {pair.quote_u}</b>\n"
        f"{conv_line_1}\n"
        f"{conv_line_2}\n\n"
        f"{block}"
    )


# =========================
# TELEGRAM BOT
# =========================

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


def is_admin(msg: Message) -> bool:
    return msg.from_user is not None and msg.from_user.id == ADMIN_ID


@dp.message(Command("start"))
async def start(m: Message):
    await m.answer(
        "FX bot online.\n"
        "Команды (только админ):\n"
        "/addpair USD RUB\n"
        "/delpair USD RUB\n"
        "/listpairs\n"
        "/scan — запустить скан вручную\n"
    )


@dp.message(Command("addpair"))
async def addpair(m: Message):
    if not is_admin(m):
        return

    parts = (m.text or "").split()
    if len(parts) != 3:
        await m.answer("Формат: /addpair USD RUB")
        return

    base = parts[1].upper().strip()
    quote = parts[2].upper().strip()
    if len(base) != 3 or len(quote) != 3:
        await m.answer("Валюты должны быть 3 буквы (ISO), пример: USD RUB")
        return

    p = Pair(base, quote)
    await db_add_pair(p)
    asyncio.create_task(ensure_7d_history(p))

    await m.answer(f"✅ Добавил пару: <b>{p.key}</b>", parse_mode="HTML")


@dp.message(Command("delpair"))
async def delpair(m: Message):
    if not is_admin(m):
        return

    parts = (m.text or "").split()
    if len(parts) != 3:
        await m.answer("Формат: /delpair USD RUB")
        return

    p = Pair(parts[1].upper().strip(), parts[2].upper().strip())
    await db_del_pair(p)
    await m.answer(f"🗑 Удалил пару: <b>{p.key}</b>", parse_mode="HTML")


@dp.message(Command("listpairs"))
async def listpairs(m: Message):
    if not is_admin(m):
        return

    pairs = await db_list_pairs()
    if not pairs:
        await m.answer("Пары пустые. Добавь: /addpair USD RUB")
        return

    text = "<b>Текущие пары:</b>\n" + "\n".join(f"• <code>{p.key}</code>" for p in pairs)
    await m.answer(text, parse_mode="HTML")


@dp.message(Command("scan"))
async def manual_scan(m: Message):
    if not is_admin(m):
        return
    await m.answer("Ок, сканирую сейчас…")
    await scan_and_push()


async def scan_and_push():
    pairs = await db_list_pairs()
    if not pairs:
        return

    currencies: Set[str] = set()
    for p in pairs:
        currencies.add(p.base_u)
        currencies.add(p.quote_u)
    currencies.add("USD")
    currencies.add("RUB")

    anchor_rates = await fetch_latest_rates(currencies)

    now_ts = int(datetime.now(timezone.utc).timestamp())
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for p in pairs:
        await ensure_7d_history(p)

        try:
            rate = cross_rate(anchor_rates, p.base_u, p.quote_u)
        except Exception as e:
            await bot.send_message(
                CHANNEL_ID,
                f"❗️{p.key}: не смог получить курс (<code>{escape_code(str(e))}</code>)",
                parse_mode="HTML",
            )
            await asyncio.sleep(POST_SLEEP)
            continue

        prev = await db_last_rate(p)
        await db_insert_tick(now_ts, p, rate)

        try:
            usd_to_quote = cross_rate(anchor_rates, "USD", p.quote_u)
            rub_to_quote = cross_rate(anchor_rates, "RUB", p.quote_u)
            conv_100_usd = usd_to_quote * 100.0
            conv_1000_rub = rub_to_quote * 1000.0
        except Exception:
            conv_100_usd = float("nan")
            conv_1000_rub = float("nan")

        series = await db_series_7d(p)
        png = make_chart_png(p, series)
        photo = BufferedInputFile(png, filename=f"{p.base_u}_{p.quote_u}_7d.png")

        caption = build_caption(p, now_str, rate, prev, conv_100_usd, conv_1000_rub)

        try:
            await bot.send_photo(CHANNEL_ID, photo=photo, caption=caption, parse_mode="HTML")
        except Exception:
            await bot.send_message(CHANNEL_ID, caption, parse_mode="HTML")

        await asyncio.sleep(POST_SLEEP)


async def scheduler_loop():
    await asyncio.sleep(3)
    while True:
        try:
            await scan_and_push()
        except Exception as e:
            try:
                await bot.send_message(
                    CHANNEL_ID,
                    f"⚠️ scan error: <code>{escape_code(str(e))}</code>",
                    parse_mode="HTML",
                )
            except Exception:
                pass
        await asyncio.sleep(SCAN_EVERY_SECONDS)


async def main():
    await db_init()
    asyncio.create_task(scheduler_loop())
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
