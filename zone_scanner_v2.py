#!/usr/bin/env python3
"""
Zone Scanner 3.0 - Supply & Demand scanner for NSE stocks (top-down: Monthly > Weekly > Daily > 1H)

Rule-based version of the supply/demand method taught by tools like GTF Eye
(base + explosive leg-out = zone, fresh vs tested, top-down confluence, flip zones).
It is NOT GTF's proprietary system, so zones will differ from any hand-drawn list.

NEW in 3.0  (GTF-style rules, from GTF's free "Trading in the Zone" course + public descriptions)
  * Exception marking : if the leg-in wick pokes beyond the base, the distal (SL) line moves to
                        the leg-in wick extreme (flagged "Exc")
  * Follow-through    : two strong leg-out candles in a row count as one leg-out (pattern + "+FT")
  * Strategy modes    : GTF (strict: fresh + market direction + higher-TF confluence + RR >= 3),
                        Top-down, All zones
  * Entry styles      : Aggressive (limit at proximal) / Conservative (wait for confirmed bounce) /
                        Dynamic (aggressive on fresh+HTF zones, else conservative)
  * Checklist + score breakdown for every setup (why it scored what it scored)
  * Position sizing   : quantity from your capital and risk % per trade
  * Chart overlay     : weekly / monthly zones drawn on the daily / hourly chart
  * Save your own watchlist inside the page link

NEW in 2.0
  * Zone lifecycle : FRESH -> TESTED -> BROKEN (close beyond distal line), plus FLIP zones
                     (a broken demand becomes supply and vice-versa)
  * "Price hit, then what?" : every touch of every zone is replayed as a trade
                     (entry at proximal, SL beyond distal, target N x R) -> WIN / LOSS / HELD / OPEN
                     so each zone shows Touches, Wins, Losses, Win-rate, Avg R and an Outcome
                     (PROFITABLE / HELD / SWEPT / BROKEN / FRESH / TESTING)
  * Gap zones (GAP) besides DBR / RBR / RBD / DBD
  * Curve / location filter (demand in discount, supply in premium)
  * Score out of 100 + grade A/B/C
  * Pattern statistics (which patterns break most / pay best on YOUR watch-list)
  * Streamlit app: multi-stock scan, REFRESH button, zone chart, CSV download
  * Still works from the terminal (CLI)

Setup:
    pip install yfinance pandas numpy streamlit plotly

Run the app:
    streamlit run zone_scanner_v3.py

Run from terminal:
    python zone_scanner_v3.py --tf D,W --dir long
    python zone_scanner_v3.py --symbols RELIANCE TCS "M&M" --tf H,D
    python zone_scanner_v3.py --symbols-file my_list.txt --min-rr 2.5

Data = Yahoo Finance (free, ~15 min delayed, can have gaps). Educational tool, not
investment advice. The backtest is a simple replay on past candles (no costs/slippage).
"""
import argparse
import re
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
NIFTY50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "SBIN", "ITC",
    "HINDUNILVR", "LT", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA",
    "M&M", "NTPC", "POWERGRID", "ULTRACEMCO", "TITAN", "ASIANPAINT", "ONGC", "COALINDIA",
    "WIPRO", "HCLTECH", "TECHM", "NESTLEIND", "JSWSTEEL", "TATASTEEL", "ADANIPORTS",
    "ADANIENT", "BAJAJFINSV", "HINDALCO", "GRASIM", "CIPLA", "DRREDDY", "EICHERMOT",
    "BPCL", "HEROMOTOCO", "INDUSINDBK", "APOLLOHOSP", "BRITANNIA", "SBILIFE", "HDFCLIFE",
    "TRENT", "BEL", "SHRIRAMFIN", "JIOFIN", "ETERNAL", "DIVISLAB", "TATACONSUM", "BAJAJ-AUTO",
]
NEXT50 = [  # approximate list - symbols Yahoo can't find are reported as "No data"
    "ADANIGREEN", "ADANIPOWER", "AMBUJACEM", "BANKBARODA", "BERGEPAINT", "BOSCHLTD", "CANBK",
    "CHOLAFIN", "COLPAL", "DABUR", "DLF", "DMART", "GAIL", "GODREJCP", "HAVELLS", "ICICIGI",
    "ICICIPRULI", "INDIGO", "IOC", "IRCTC", "JINDALSTEL", "LODHA", "MARICO", "MOTHERSON",
    "NAUKRI", "PFC", "PIDILITIND", "PNB", "RECLTD", "SIEMENS", "SRF", "TORNTPHARM", "TVSMOTOR",
    "VBL", "VEDL", "ZYDUSLIFE", "ABB", "HAL", "POLYCAB", "CGPOWER", "TATAPOWER", "HDFCAMC",
]
INDEX_SYMBOL = "^NSEI"

TF_CONFIG = {  # yfinance interval / history length
    "M": dict(interval="1mo", period="15y"),
    "W": dict(interval="1wk", period="8y"),
    "D": dict(interval="1d", period="3y"),
    "H": dict(interval="1h", period="180d"),
}
TF_ORDER = "MWDH"
# Higher timeframes used for confluence/trend, nearest first (top-down)
HTF_OF = {"M": [], "W": ["M"], "D": ["W", "M"], "H": ["D", "W"]}

P = dict(
    leg_mult=1.5,        # leg-out candle body >= 1.5 x ATR  (explosive move)
    leg_body_ratio=0.6,  # leg-out body >= 60% of its own range (strong close)
    base_body_atr=0.5,   # base candle body <= 0.5 x ATR     (indecision)
    max_base=3,          # base = 1 to 3 candles
    max_zone_atr=2.5,    # skip zones taller than 2.5 x ATR (poor risk-reward)
    max_tests=1,         # skip setups whose zone was retested more than this
    approach_atr=1.5,    # "approaching" = price within 1.5 x ATR of the zone edge
    react_bars=3,        # look-back (candles) for a reaction
    react_atr=0.5,       # bounce of >= 0.5 x ATR away from zone = "reacting"
    sl_buffer_atr=0.1,   # SL placed this far beyond the distal line
    fallback_rr=3.0,     # live-trade target when no opposite zone is found
    # ---- 2.0 ----
    use_gaps=True,       # add gap zones
    gap_atr=0.5,         # gap must be >= 0.5 x ATR
    use_flips=True,      # broken zones become opposite (flip) zones
    test_rr=2.0,         # backtest target for each touch (x risk)
    hold_bars=15,        # backtest window after a touch; no result by then = HELD
    curve_lookback=120,  # candles used for the premium/discount location
    # ---- 3.0 (GTF-style) ----
    exception_marking=True,   # distal line extends to the leg-in wick when it pokes beyond the base
    use_followthrough=True,   # two strong leg-out candles in a row = one leg-out
    ft_each=0.6,              # each follow-through candle body >= 0.6 x ATR
    ft_sum=1.3,               # together >= 1.3 x leg_mult x ATR
    entry_mode="aggressive",  # aggressive / conservative / dynamic
)
TICK = 0.05


@dataclass
class Zone:
    tf: str
    kind: str          # DEMAND / SUPPLY
    pattern: str       # DBR, RBR (demand) | RBD, DBD (supply) | GAP | FLIP
    proximal: float    # edge nearest to price
    distal: float      # far edge (stop-loss side)
    formed: pd.Timestamp
    base_len: int
    legout_atr: float
    tests: int = 0             # retests BEFORE the current approach
    state: str = "FRESH"       # FRESH / TESTED / BROKEN
    outcome: str = "FRESH"     # FRESH / TESTING / PROFITABLE / HELD / SWEPT / BROKEN
    broken_on: pd.Timestamp = None
    touches: list = field(default_factory=list)
    wins: int = 0
    losses: int = 0
    held: int = 0
    closed: int = 0
    sum_r: float = 0.0
    exception: bool = False

    @property
    def win_rate(self):
        return round(self.wins / self.closed * 100, 1) if self.closed else np.nan

    @property
    def avg_r(self):
        return round(self.sum_r / self.closed, 2) if self.closed else np.nan


# --------------------------------------------------------------------------- #
# Indicators / helpers
# --------------------------------------------------------------------------- #
def atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def trend(df, fast=20, slow=50):
    if df is None or len(df) < slow + 5:
        return "NA"
    c = df["Close"]
    ef, es = c.ewm(span=fast, adjust=False).mean().iloc[-1], c.ewm(span=slow, adjust=False).mean().iloc[-1]
    last = c.iloc[-1]
    if last > ef > es:
        return "UP"
    if last < ef < es:
        return "DOWN"
    return "SIDEWAYS"


def tick(x):
    return round(round(x / TICK) * TICK, 2)


def overlap(a, b):
    a_lo, a_hi = sorted((a.proximal, a.distal))
    b_lo, b_hi = sorted((b.proximal, b.distal))
    return a_lo <= b_hi and b_lo <= a_hi


def _atr_at(a, q):
    v = a[q]
    return v if not np.isnan(v) else float(np.nanmean(a))


# --------------------------------------------------------------------------- #
# Zone life-cycle: replay candles after a zone forms
# --------------------------------------------------------------------------- #
def replay(kind, prox, dist, start, ctx):
    """Walk candles after the zone formed. Returns (touch_indices, broken_index|None).
    BROKEN = a candle CLOSES beyond the distal line. A touch = price enters the zone."""
    o, h, l, c, a, n, idx = ctx
    long_ = kind == "DEMAND"
    touches, broken, inside = [], None, False
    for q in range(start, n):
        if (long_ and c[q] < dist) or (not long_ and c[q] > dist):
            broken = q
            break
        touching = l[q] <= prox if long_ else h[q] >= prox
        if touching and not inside:
            touches.append(q)
        inside = touching
    return touches, broken


def sim_touch(kind, prox, dist, q, ctx, p):
    """"What happened after price hit the zone?"  Limit entry at proximal, SL beyond distal.
    WIN  = reached test_rr x risk first | LOSS = stopped out first
    HELD = zone survived hold_bars but target not reached | OPEN = window not finished yet
    SL is checked before target inside a candle (conservative)."""
    o, h, l, c, a, n, idx = ctx
    long_ = kind == "DEMAND"
    buf = p["sl_buffer_atr"] * _atr_at(a, q)
    sl = dist - buf if long_ else dist + buf
    risk = abs(prox - sl)
    if risk <= 0:
        return "HELD", 0.0
    rr = p["test_rr"]
    tgt = prox + rr * risk if long_ else prox - rr * risk
    last = min(n - 1, q + p["hold_bars"])
    for k in range(q, last + 1):
        if (long_ and l[k] <= sl) or (not long_ and h[k] >= sl):
            return "LOSS", -1.0
        if k > q and ((long_ and h[k] >= tgt) or (not long_ and l[k] <= tgt)):
            return "WIN", rr
    r = ((c[last] - prox) if long_ else (prox - c[last])) / risk
    return ("HELD" if q + p["hold_bars"] <= n - 1 else "OPEN"), round(float(r), 2)


def build_zone(tf, kind, pattern, prox, dist, formed_i, start, base_len, legout, ctx, p):
    o, h, l, c, a, n, idx = ctx
    touch_i, broken_i = replay(kind, prox, dist, start, ctx)
    touches = []
    for q in touch_i:
        res, r = sim_touch(kind, prox, dist, q, ctx, p)
        touches.append(dict(date=idx[q], result=res, r=r))
    done = [t for t in touches if t["result"] != "OPEN"]
    z = Zone(tf, kind, pattern, float(prox), float(dist), idx[formed_i], base_len, float(legout))
    z.touches = touches
    z.tests = sum(1 for q in touch_i if q < n - p["react_bars"])
    z.wins = sum(t["result"] == "WIN" for t in done)
    z.losses = sum(t["result"] == "LOSS" for t in done)
    z.held = sum(t["result"] == "HELD" for t in done)
    z.closed = len(done)
    z.sum_r = float(sum(t["r"] for t in done))
    if broken_i is not None:
        z.state, z.outcome, z.broken_on = "BROKEN", "BROKEN", idx[broken_i]
    else:
        z.state = "FRESH" if z.tests == 0 else "TESTED"
        if not touches:
            z.outcome = "FRESH"
        elif z.wins > 0:
            z.outcome = "PROFITABLE"
        elif touches[-1]["result"] == "OPEN":
            z.outcome = "TESTING"
        elif touches[-1]["result"] == "LOSS":
            z.outcome = "SWEPT"       # wicked through the SL area but never closed beyond distal
        else:
            z.outcome = "HELD"
    return z, broken_i


# --------------------------------------------------------------------------- #
# Zone detection  (base + leg-out, gaps, flips)
# --------------------------------------------------------------------------- #
def find_zones(df, tf, p=P):
    d = df[["Open", "High", "Low", "Close"]].dropna()
    if len(d) < 40:
        return []
    idx = d.index
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    a = atr(d).to_numpy()
    n = len(d)
    body, rng = np.abs(c - o), h - l
    ctx = (o, h, l, c, a, n, idx)
    cands = []  # kind, pattern, prox, dist, formed_i, base_len, legout_atr, exception_marked

    for lo in range(20, n):                      # lo = (first) leg-out candle
        ref = a[lo - 1]
        if np.isnan(ref) or ref <= 0 or rng[lo] <= 0:
            continue
        strong = body[lo] >= p["leg_mult"] * ref and body[lo] / rng[lo] >= p["leg_body_ratio"]
        ft = False                               # follow-through: two strong leg-outs in a row
        if not strong and p["use_followthrough"] and lo + 1 < n and rng[lo + 1] > 0:
            ft = ((c[lo] > o[lo]) == (c[lo + 1] > o[lo + 1])
                  and body[lo] >= p["ft_each"] * ref and body[lo + 1] >= p["ft_each"] * ref
                  and body[lo] / rng[lo] >= p["leg_body_ratio"]
                  and body[lo + 1] / rng[lo + 1] >= p["leg_body_ratio"]
                  and body[lo] + body[lo + 1] >= p["ft_sum"] * p["leg_mult"] * ref)
        if not (strong or ft):
            continue
        end = lo + 1 if ft else lo               # candle that completes the leg-out
        leg = (body[lo] + body[lo + 1]) if ft else body[lo]
        tag = "+FT" if ft else ""
        base, j = [], lo - 1                     # walk back to collect base candles
        while j >= 2 and len(base) < p["max_base"]:
            if np.isnan(a[j]) or body[j] > p["base_body_atr"] * a[j]:
                break
            base.append(j)
            j -= 1
        if not base:
            continue
        b_last, b_first = base[0], base[-1]
        li = b_first - 1                         # leg-in candle
        bs = slice(b_first, b_last + 1)
        base_hi, base_lo = h[bs].max(), l[bs].min()
        body_top = np.maximum(o[bs], c[bs]).max()
        body_bot = np.minimum(o[bs], c[bs]).min()
        legin_down = c[li] < o[li]
        if c[lo] > o[lo]:                        # bullish leg-out -> demand
            if c[end] <= base_hi:
                continue
            dist, exc = base_lo, False
            if p["exception_marking"] and l[li] < base_lo:   # exception marking
                dist, exc = l[li], True
            cands.append(("DEMAND", ("DBR" if legin_down else "RBR") + tag, body_top, dist, end,
                          len(base), leg / ref, exc))
        else:                                    # bearish leg-out -> supply
            if c[end] >= base_lo:
                continue
            dist, exc = base_hi, False
            if p["exception_marking"] and h[li] > base_hi:   # exception marking
                dist, exc = h[li], True
            cands.append(("SUPPLY", ("DBD" if legin_down else "RBD") + tag, body_bot, dist, end,
                          len(base), leg / ref, exc))

    if p["use_gaps"]:
        for i in range(21, n):
            ref = a[i - 1]
            if np.isnan(ref) or ref <= 0:
                continue
            if l[i] - h[i - 1] >= p["gap_atr"] * ref and c[i] > o[i]:
                cands.append(("DEMAND", "GAP", l[i], h[i - 1], i, 1, (c[i] - h[i - 1]) / ref, False))
            elif l[i - 1] - h[i] >= p["gap_atr"] * ref and c[i] < o[i]:
                cands.append(("SUPPLY", "GAP", h[i], l[i - 1], i, 1, (l[i - 1] - c[i]) / ref, False))

    zones, seen = [], set()
    for kind, pat, prox, dist, fi, bl, lg, exc in cands:
        key = (kind, round(float(prox), 2), round(float(dist), 2))
        if key in seen:
            continue
        seen.add(key)
        height, ref = abs(prox - dist), a[fi - 1]
        if height <= 0 or height > p["max_zone_atr"] * ref:
            continue
        z, broken_i = build_zone(tf, kind, pat, prox, dist, fi, fi + 1, bl, lg, ctx, p)
        z.exception = exc
        zones.append(z)
        if p["use_flips"] and broken_i is not None and broken_i < n:
            # role reversal: broken demand -> supply (and vice-versa) between the old edges
            fk = "SUPPLY" if kind == "DEMAND" else "DEMAND"
            brk_atr = body[broken_i] / _atr_at(a, broken_i)
            fz, _ = build_zone(tf, fk, "FLIP", dist, prox, broken_i, broken_i + 1, bl, brk_atr, ctx, p)
            if fz.state != "BROKEN":
                zones.append(fz)
    return zones


def zone_status(z, d, a_last, p=P):
    """Live position of price vs an unbroken zone: INSIDE / REACTING / APPROACHING / FAR."""
    last = d["Close"].iloc[-1]
    w = d.iloc[-p["react_bars"]:]
    if z.kind == "DEMAND":
        if last <= z.proximal:
            return "INSIDE", 0.0
        gap = (last - z.proximal) / a_last
        if (w["Low"] <= z.proximal).any() and (last - w["Low"].min()) / a_last >= p["react_atr"] \
                and gap <= p["approach_atr"]:
            return "REACTING", gap
    else:
        if last >= z.proximal:
            return "INSIDE", 0.0
        gap = (z.proximal - last) / a_last
        if (w["High"] >= z.proximal).any() and (w["High"].max() - last) / a_last >= p["react_atr"] \
                and gap <= p["approach_atr"]:
            return "REACTING", gap
    return ("APPROACHING", gap) if gap <= p["approach_atr"] else ("FAR", gap)


def trade_plan(z, cmp_, a_last, opp_zones, p=P, emode="aggressive"):
    """aggressive = limit order at the proximal line; conservative = enter at market after a confirmed bounce."""
    buf = p["sl_buffer_atr"] * a_last
    if z.kind == "DEMAND":
        entry = cmp_ if emode == "conservative" else min(cmp_, z.proximal)
        sl = z.distal - buf
        risk = entry - sl
        above = sorted(o.proximal for o in opp_zones if o.proximal > entry)
        target = above[0] if above else entry + p["fallback_rr"] * risk
        tgt_src = "zone" if above else f"{p['fallback_rr']:.0f}R"
    else:
        entry = cmp_ if emode == "conservative" else max(cmp_, z.proximal)
        sl = z.distal + buf
        risk = sl - entry
        below = sorted((o.proximal for o in opp_zones if o.proximal < entry), reverse=True)
        target = below[0] if below else entry - p["fallback_rr"] * risk
        tgt_src = "zone" if below else f"{p['fallback_rr']:.0f}R"
    if risk <= 0:
        return None
    rr = abs(target - entry) / risk
    return dict(entry=tick(entry), sl=tick(sl), target=tick(target), tgt_src=tgt_src, rr=round(rr, 2))


def curve_label(d, z, p=P):
    w = d.iloc[-p["curve_lookback"]:]
    lo, hi = w["Low"].min(), w["High"].max()
    pos = 0.5 if hi <= lo else float(np.clip(((z.proximal + z.distal) / 2 - lo) / (hi - lo), 0, 1))
    return "DISCOUNT" if pos <= 0.4 else "PREMIUM" if pos >= 0.6 else "MID"


# --------------------------------------------------------------------------- #
# Top-down logic + scoring
# --------------------------------------------------------------------------- #
def market_bias(idx_frames):
    tw, td = trend(idx_frames.get("W")), trend(idx_frames.get("D"))
    if tw == "UP" and td != "DOWN":
        return "BULLISH", tw, td
    if tw == "DOWN" and td != "UP":
        return "BEARISH", tw, td
    return "NEUTRAL", tw, td


def score_row(z, conf, trend_ok, market_ok, rr, curve_ok, p=P):
    parts = {
        "Strength": min(z.legout_atr / (2 * p["leg_mult"]), 1) * 20,
        "Base": (p["max_base"] - z.base_len + 1) / p["max_base"] * 10,
        "Fresh": 15 if z.tests == 0 else (10 if z.wins > 0 and z.losses == 0 else 4),
        "HTF": min(sum({"M": 15, "W": 10, "D": 5}.get(t, 0) for t in conf), 20),
        "Trend": 10 if trend_ok else 0,
        "Market": 10 if market_ok else 0,
        "RR": min(rr / 3, 1) * 10,
        "Curve": 5 if curve_ok else 0,
    }
    parts = {k: round(v, 1) for k, v in parts.items()}
    return round(sum(parts.values()), 1), parts


def grade(s):
    return "A" if s >= 75 else "B" if s >= 60 else "C"


def checklist(z, conf, trend_ok, market_ok, rr, curve_ok):
    def ok(b, t):
        return ("✔" if b else "✘") + t
     if __name__ == "__main__":
    if _in_streamlit():
        run_ui()
    else:
        cli()
