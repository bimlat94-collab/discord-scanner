#!/usr/bin/env python3
"""
Zero-Lag MA Trend Levels (ChartPrime port) + Traditional Pivot Points scanner.
Sends alerts to Discord via webhook. Designed to run on GitHub Actions.

Config via environment variables (all optional except DISCORD_WEBHOOK_URL):
  DISCORD_WEBHOOK_URL  Discord webhook (set as GitHub secret)
  TICKERS              Comma-separated override, e.g. "AAPL,MSFT"
  INTERVAL             yfinance interval, default 15m
  PERIOD               yfinance history, default 60d (15m max; ATR(200) needs history)
  ZLMA_LENGTH          default 15
  PIVOT_TF             D, W or M  (pivot period), default D
  LOOKBACK_BARS        how many recent closed bars to check, default 2
  ONLY_CONFLUENCE      true = alert only when a pivot level is near the signal
  CONFLUENCE_ATR       distance (in ATR) that counts as "near", default 0.5
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

WEBHOOK = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
INTERVAL = os.getenv("INTERVAL", "15m")
PERIOD = os.getenv("PERIOD", "60d")
LENGTH = int(os.getenv("ZLMA_LENGTH", "15"))
ATR_LEN = 200
PIVOT_TF = os.getenv("PIVOT_TF", "D").upper()
LOOKBACK = int(os.getenv("LOOKBACK_BARS", "2"))
ONLY_CONFLUENCE = os.getenv("ONLY_CONFLUENCE", "false").lower() == "true"
CONFLUENCE_ATR = float(os.getenv("CONFLUENCE_ATR", "0.5"))
STATE_FILE = Path("state/sent.json")

# Trade plan settings
SL_MODE = os.getenv("SL_MODE", "structure").lower()        # structure | atr
SL_BUFFER_ATR = float(os.getenv("SL_BUFFER_ATR", "0.25"))  # buffer beyond structure, in ATR
SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "2.0"))       # stop distance when SL_MODE=atr
MIN_RISK_ATR = float(os.getenv("MIN_RISK_ATR", "1.0"))     # stop is never closer than this
_rr = [float(x) for x in os.getenv("TP_RR", "1.5,3").split(",") if x.strip()]
TP_RR = (_rr + [_rr[0] * 2])[:2]                           # TP1 / TP2 in R multiples

LEVEL_ORDER = ["S5", "S4", "S3", "S2", "S1", "P", "R1", "R2", "R3", "R4", "R5"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_symbols():
    env = os.getenv("TICKERS")
    if env:
        return [s.strip().upper() for s in env.split(",") if s.strip()]
    out = []
    for line in Path("tickers.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.append(line.upper())
    return list(dict.fromkeys(out))


def interval_minutes():
    if INTERVAL.endswith("m"):
        return int(INTERVAL[:-1])
    if INTERVAL.endswith("h"):
        return int(INTERVAL[:-1]) * 60
    return None


def drop_incomplete_bar(df):
    """Drop the still-forming bar so signals only fire on closed bars."""
    if df.empty:
        return df
    ny = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
    mins = interval_minutes()
    if mins is None:  # daily: wait until after the 4pm ET close
        if df.index[-1].date() == ny.date() and (ny.hour, ny.minute) < (16, 10):
            return df.iloc[:-1]
        return df
    # intraday: bar is complete only once its end time has passed
    if df.index[-1] + timedelta(minutes=mins) > ny:
        return df.iloc[:-1]
    return df


def fetch(symbols):
    import yfinance as yf

    raw = yf.download(
        symbols, period=PERIOD, interval=INTERVAL, group_by="ticker",
        auto_adjust=False, progress=False, threads=True,
    )
    out = {}
    for s in symbols:
        try:
            df = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = drop_incomplete_bar(df)
            if len(df) >= 250:
                out[s] = df
            else:
                print(f"[skip] {s}: only {len(df)} bars")
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {s}: {e}")
    return out


# ----------------------------------------------------------------------------
# Indicator 1: Zero-Lag MA Trend Levels (port of ChartPrime Pine v5 script)
# ----------------------------------------------------------------------------
def rma(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def zlma_trend_levels(df):
    c, h, l = df["close"], df["high"], df["low"]
    ema = c.ewm(span=LENGTH, adjust=False).mean()
    correction = c + (c - ema)
    zlma = correction.ewm(span=LENGTH, adjust=False).mean()

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = rma(tr, ATR_LEN)

    sig_up = (zlma > ema) & (zlma.shift(1) <= ema.shift(1))   # ta.crossover(zlma, ema)
    sig_dn = (zlma < ema) & (zlma.shift(1) >= ema.shift(1))   # ta.crossunder(zlma, ema)

    # Trend-level box: re-drawn on every signal, then carried forward
    n = len(df)
    top = np.full(n, np.nan)
    bot = np.full(n, np.nan)
    t = b = np.nan
    zl, a = zlma.to_numpy(), atr.to_numpy()
    up_a, dn_a = sig_up.to_numpy(), sig_dn.to_numpy()
    for i in range(n):
        if up_a[i]:
            t, b = zl[i], zl[i] - a[i]
        elif dn_a[i]:
            t, b = zl[i] + a[i], zl[i]
        top[i], bot[i] = t, b
    top_s = pd.Series(top, index=df.index)
    bot_s = pd.Series(bot, index=df.index)

    sig_any = sig_up | sig_dn
    no_sig = ~sig_any & ~sig_any.shift(1, fill_value=False)
    # ▼ : high crosses under box bottom, bearish regime (ema > zlma)
    lbl_dn = (h < bot_s) & (h.shift(1) >= bot_s.shift(1)) & no_sig & (ema > zlma)
    # ▲ : low crosses over box top, bullish regime (ema < zlma)
    lbl_up = (l > top_s) & (l.shift(1) <= top_s.shift(1)) & no_sig & (ema < zlma)

    return pd.DataFrame({
        "ema": ema, "zlma": zlma, "atr": atr, "top": top_s, "bot": bot_s,
        "sig_up": sig_up, "sig_dn": sig_dn, "lbl_up": lbl_up, "lbl_dn": lbl_dn,
    })


# ----------------------------------------------------------------------------
# Indicator 2: Traditional pivot points (levels from the PREVIOUS period)
# ----------------------------------------------------------------------------
def traditional_pivots(df):
    rule = {"D": "D", "W": "W-FRI", "M": "ME"}[PIVOT_TF]
    agg = df.resample(rule).agg({"high": "max", "low": "min", "close": "last"}).dropna()
    # A period's levels become valid the day after that period ends
    agg.index = agg.index.normalize() + pd.Timedelta(days=1)
    prev = agg.reindex(df.index, method="ffill")
    H, L, C = prev["high"], prev["low"], prev["close"]

    P = (H + L + C) / 3
    return pd.DataFrame({
        "P": P,
        "R1": P * 2 - L,         "S1": P * 2 - H,
        "R2": P + (H - L),       "S2": P - (H - L),
        "R3": P * 2 + (H - 2 * L), "S3": P * 2 - (2 * H - L),
        "R4": P * 3 + (H - 3 * L), "S4": P * 3 - (3 * H - L),
        "R5": P * 4 + (H - 4 * L), "S5": P * 4 - (4 * H - L),
    })


# ----------------------------------------------------------------------------
# Scan
# ----------------------------------------------------------------------------
def trade_plan(direction, entry, atr, box_bot, box_top, bar_low, bar_high):
    """Entry = signal bar close. Stop beyond the trend-level box / bar extreme."""
    buf = SL_BUFFER_ATR * atr
    if direction == "bull":
        if SL_MODE == "atr":
            sl = entry - SL_ATR_MULT * atr
        else:
            sl = min(x for x in (box_bot, bar_low) if not np.isnan(x)) - buf
        sl = min(sl, entry - MIN_RISK_ATR * atr)
        risk = entry - sl
        tps = [entry + r * risk for r in TP_RR]
    else:
        if SL_MODE == "atr":
            sl = entry + SL_ATR_MULT * atr
        else:
            sl = max(x for x in (box_top, bar_high) if not np.isnan(x)) + buf
        sl = max(sl, entry + MIN_RISK_ATR * atr)
        risk = sl - entry
        tps = [entry - r * risk for r in TP_RR]
    return {"entry": entry, "sl": sl, "tp": tps, "rr": TP_RR, "risk": risk, "risk_atr": risk / atr}


def plan_fields(a, fmt):
    p = a["plan"]
    side = "LONG 🟢" if a["direction"] == "bull" else "SHORT 🔴"
    fields = [
        {"name": f"{side} entry", "value": fmt(p["entry"]), "inline": True},
        {"name": "🛑 Stop loss", "value": fmt(p["sl"]), "inline": True},
        {"name": "Risk", "value": f"{fmt(p['risk'])} ({p['risk_atr']:.1f} ATR)", "inline": True},
        {"name": f"🎯 TP1 ({p['rr'][0]:g}R)", "value": fmt(p["tp"][0]), "inline": True},
        {"name": f"🎯 TP2 ({p['rr'][1]:g}R)", "value": fmt(p["tp"][1]), "inline": True},
    ]
    nxt = a["next_res"] if a["direction"] == "bull" else a["next_sup"]
    if nxt:
        r_mult = abs(nxt[0] - p["entry"]) / p["risk"]
        warn = " ⚠ before TP1" if r_mult < p["rr"][0] else ""
        fields.append({"name": "Next pivot in path", "value": f"{nxt[1]} {fmt(nxt[0])} = {r_mult:.1f}R{warn}", "inline": True})
    return fields


EVENTS = [
    ("sig_up", "ZLMA Bullish Cross", "bull", "🟢"),
    ("sig_dn", "ZLMA Bearish Cross", "bear", "🔴"),
    ("lbl_up", "Trend Level ▲ (bull breakout above level)", "bull", "🔼"),
    ("lbl_dn", "Trend Level ▼ (bear breakdown below level)", "bear", "🔽"),
]


def analyze(symbol, df, lookback=None):
    lookback = lookback or LOOKBACK
    ind = zlma_trend_levels(df)
    piv = traditional_pivots(df)
    alerts = []

    for i in range(len(df) - lookback, len(df)):
        row, prow, bar = ind.iloc[i], piv.iloc[i], df.iloc[i]
        if prow.isna().any():
            continue
        close, atr = float(bar["close"]), float(row["atr"])
        levels = {k: float(prow[k]) for k in LEVEL_ORDER}

        near = {
            k: v for k, v in levels.items()
            if abs(v - close) <= CONFLUENCE_ATR * atr
            or (not np.isnan(row["bot"]) and row["bot"] <= v <= row["top"])
        }
        above = sorted([(v, k) for k, v in levels.items() if v > close])
        below = sorted([(v, k) for k, v in levels.items() if v <= close], reverse=True)

        for col, label, direction, emoji in EVENTS:
            if not bool(row[col]):
                continue
            if ONLY_CONFLUENCE and not near:
                continue
            alerts.append({
                "symbol": symbol, "kind": label, "direction": direction, "emoji": emoji,
                "date": df.index[i].strftime("%Y-%m-%d %H:%M" if INTERVAL != "1d" else "%Y-%m-%d"),
                "close": close, "atr": atr,
                "box": (float(row["bot"]), float(row["top"])),
                "next_res": above[0] if above else None,
                "next_sup": below[0] if below else None,
                "pivot": levels["P"],
                "near": near,
                "plan": trade_plan(
                    direction, close, atr, float(row["bot"]), float(row["top"]),
                    float(bar["low"]), float(bar["high"])),
            })
    return alerts


# ----------------------------------------------------------------------------
# Discord + dedupe state
# ----------------------------------------------------------------------------
def to_embed(a):
    fmt = lambda x: f"{x:,.2f}"  # noqa: E731
    fields = [
        {"name": "Trend level box", "value": f"{fmt(a['box'][0])} – {fmt(a['box'][1])}", "inline": True},
        {"name": "ATR(200)", "value": fmt(a["atr"]), "inline": True},
        {"name": f"Pivot ({PIVOT_TF})", "value": fmt(a["pivot"]), "inline": True},
    ]
    if a["next_res"]:
        fields.append({"name": "Next resistance", "value": f"{a['next_res'][1]} {fmt(a['next_res'][0])}", "inline": True})
    if a["next_sup"]:
        fields.append({"name": "Next support", "value": f"{a['next_sup'][1]} {fmt(a['next_sup'][0])}", "inline": True})
    if a["near"]:
        txt = ", ".join(f"{k} {fmt(v)}" for k, v in a["near"].items())
        fields.append({"name": "⚡ Pivot confluence", "value": txt, "inline": False})
    return {
        "title": f"{a['emoji']} {a['symbol']} — {a['kind']}",
        "description": f"Close **{fmt(a['close'])}** · bar {a['date']}",
        "color": 0x30D453 if a["direction"] == "bull" else 0x4043F1,
        "fields": plan_fields(a, fmt) + fields,
        "footer": {"text": "ZLMA Trend Levels + Pivots | Entry = bar close. Not financial advice."},
    }


def send_discord(alerts):
    embeds = [to_embed(a) for a in alerts]
    for i in range(0, len(embeds), 10):  # Discord max 10 embeds / message
        payload = {"content": "📡 **Scanner alerts**" if i == 0 else None, "embeds": embeds[i:i + 10]}
        for _ in range(3):
            r = requests.post(WEBHOOK, json=payload, timeout=20)
            if r.status_code == 429:
                time.sleep(float(r.json().get("retry_after", 2)) + 0.5)
                continue
            r.raise_for_status()
            break
        time.sleep(1)


def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save_state(state):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    state = {k: v for k, v in state.items() if v >= cutoff}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True))


def main():
    symbols = load_symbols()
    print(f"Scanning {len(symbols)} symbols | interval={INTERVAL} pivots={PIVOT_TF}")
    data = fetch(symbols)

    state = load_state()
    new_alerts = []
    for sym, df in data.items():
        try:
            for a in analyze(sym, df):
                key = f"{sym}|{a['kind']}|{a['date']}"
                if key not in state:
                    new_alerts.append(a)
                    state[key] = datetime.now(timezone.utc).isoformat()
        except Exception as e:  # noqa: BLE001
            print(f"[error] {sym}: {e}")

    print(f"{len(new_alerts)} new alert(s)")
    for a in new_alerts:
        print(f"  {a['symbol']:<6} {a['kind']} @ {a['close']:.2f} ({a['date']})")

    if new_alerts:
        if WEBHOOK:
            send_discord(new_alerts)
        else:
            print("DISCORD_WEBHOOK_URL not set - printed only.")
    save_state(state)


if __name__ == "__main__":
    sys.exit(main())
