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
    return " ".join([ok(z.tests == 0, "Fresh"), ok(z.legout_atr >= 2, "Strong"), ok(z.base_len <= 2, "Tight"),
                     ok(bool(conf), "HTF"), ok(trend_ok, "Trend"), ok(market_ok, "Mkt"),
                     ok(curve_ok, "Curve"), ok(rr >= 3, "RR3")])


def scan_symbol(sym, frames, bias, scan_tfs, mode, p, min_rr):
    """Returns (setup_rows, history_rows). History = every zone incl. broken / profitable.
    mode: gtf (strict) | topdown | standard"""
    zones = {tf: find_zones(df, tf, p) for tf, df in frames.items() if df is not None and len(df) >= 40}
    trends = {tf: trend(df) for tf, df in frames.items() if df is not None}
    name = sym.replace(".NS", "")
    setups, hist = [], []
    for tf in scan_tfs:
        d = frames.get(tf)
        if d is None or tf not in zones:
            continue
        a_last = atr(d).iloc[-1]
        if np.isnan(a_last) or a_last <= 0:
            continue
        cmp_ = float(d["Close"].iloc[-1])
        for z in zones[tf]:
            live = "BROKEN" if z.state == "BROKEN" else zone_status(z, d, a_last, p)[0]
            long_ = z.kind == "DEMAND"
            last_touch = z.touches[-1]["result"] if z.touches else "-"
            hist.append({
                "Symbol": name, "TF": tf, "Dir": "LONG" if long_ else "SHORT", "Pattern": z.pattern,
                "Exc": "Y" if z.exception else "-",
                "Zone(prox-dist)": f"{tick(z.proximal)}-{tick(z.distal)}", "Formed": str(z.formed)[:10],
                "Lifecycle": z.state, "Outcome": z.outcome, "Live": live,
                "Touches": len(z.touches), "Wins": z.wins, "Losses": z.losses, "Held": z.held,
                "WinRate%": z.win_rate, "AvgR": z.avg_r, "Closed": z.closed, "SumR": round(z.sum_r, 2),
                "LastTouch": last_touch, "BrokenOn": str(z.broken_on)[:10] if z.broken_on is not None else "-",
                "CMP": round(cmp_, 2), "Dist%": round(abs(cmp_ - z.proximal) / cmp_ * 100, 2),
            })
            if z.state == "BROKEN" or live == "FAR" or z.tests > p["max_tests"]:
                continue
            htfs = [t for t in HTF_OF[tf] if t in zones]
            conf = [t for t in htfs if any(h.kind == z.kind and h.state != "BROKEN" and overlap(z, h)
                                           for h in zones[t])]
            parent = htfs[0] if htfs else tf
            trend_ok = trends.get(parent) == ("UP" if long_ else "DOWN")
            market_ok = bias == "NEUTRAL" or (bias == "BULLISH") == long_
            if mode == "topdown" and not (market_ok and (trend_ok or conf)):
                continue
            if mode == "gtf" and not (market_ok and trend_ok and conf and z.tests == 0):
                continue
            emode = p["entry_mode"]
            if emode == "dynamic":
                emode = "aggressive" if (z.tests == 0 and conf) else "conservative"
            if emode == "conservative" and live != "REACTING":
                continue                              # no confirmed bounce yet
            opp = [o for t in zones for o in zones[t] if o.kind != z.kind and o.state != "BROKEN"]
            plan = trade_plan(z, cmp_, a_last, opp, p, emode)
            if not plan or plan["rr"] < min_rr:
                continue
            curve = curve_label(d, z, p)
            curve_ok = curve == ("DISCOUNT" if long_ else "PREMIUM")
            sc, parts = score_row(z, conf, trend_ok, market_ok, plan["rr"], curve_ok, p)
            if mode == "gtf" and sc < 60:
                continue
            setups.append({
                "Symbol": name, "TF": tf, "Dir": "LONG" if long_ else "SHORT", "Status": live,
                "Pattern": z.pattern, "Exc": "Y" if z.exception else "-",
                "Zone(prox-dist)": f"{tick(z.proximal)}-{tick(z.distal)}",
                "CMP": round(cmp_, 2), "Dist%": round(abs(cmp_ - z.proximal) / cmp_ * 100, 2),
                "Entry": plan["entry"], "SL": plan["sl"], "Target": plan["target"],
                "T.src": plan["tgt_src"], "RR": plan["rr"], "Entry style": emode,
                "HTF-conf": ",".join(conf) or "-",
                "Fresh": "Y" if z.tests == 0 else f"N({z.tests})",
                "Outcome": z.outcome, "Touches": len(z.touches),
                "WinRate%": z.win_rate, "AvgR": z.avg_r, "Curve": curve,
                "HTF-trend": f"{parent}:{trends.get(parent, 'NA')}",
                "Formed": str(z.formed)[:10], "Score": sc, "Grade": grade(sc),
                "Checklist": checklist(z, conf, trend_ok, market_ok, plan["rr"], curve_ok),
                "Breakdown": " | ".join(f"{k} {v:g}" for k, v in parts.items()),
            })
    return setups, hist


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _extract(raw, sym):
    if raw is None or raw.empty:
        return None
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if sym in raw.columns.get_level_values(0):
                df = raw[sym]
            elif sym in raw.columns.get_level_values(1):
                df = raw.xs(sym, axis=1, level=1)
            else:
                return None
        else:
            df = raw
        df = df[["Open", "High", "Low", "Close"]].dropna()
        return df if len(df) else None
    except Exception:
        return None


def download(symbols, interval, period, chunk=40):
    import yfinance as yf  # imported lazily so the logic can be tested offline
    out = {}
    for i in range(0, len(symbols), chunk):
        part = symbols[i:i + chunk]
        raw = yf.download(part, interval=interval, period=period, group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
        for s in part:
            out[s] = _extract(raw, s)
    return out


def norm(sym):
    s = sym.strip().upper()
    return s if (s.startswith("^") or "." in s) else s + ".NS"


def parse_symbols(text):
    return [s for s in re.split(r"[,\s]+", text.upper()) if s and not s.startswith("#")]


# --------------------------------------------------------------------------- #
# One call = scan many stocks (used by both the app and the CLI)
# --------------------------------------------------------------------------- #
def run_scan(symbols, scan_tfs, mode="topdown", p=P, min_rr=2.0, loader=None, progress=None):
    """symbols: Yahoo tickers (with .NS). loader(list_of_symbols, tf) -> {symbol: DataFrame}."""
    loader = loader or (lambda syms, tf: download(syms, **TF_CONFIG[tf]))
    if mode == "gtf":
        min_rr = max(min_rr, 3.0)
    need = {"D", "W"}
    for t in scan_tfs:
        need |= {t, *HTF_OF[t]}
    need = sorted(need, key=TF_ORDER.index)
    full = list(symbols) + [INDEX_SYMBOL]
    data = {}
    for k, tf in enumerate(need):
        if progress:
            progress(k / (len(need) + 1) * 0.5, f"Downloading {tf} candles for {len(symbols)} stocks ...")
        data[tf] = loader(full, tf)
    bias, tw, td = market_bias({tf: data[tf].get(INDEX_SYMBOL) for tf in ("D", "W")})

    setups, hist, missing = [], [], []
    for i, s in enumerate(symbols):
        if progress:
            progress(0.5 + (i + 1) / len(symbols) * 0.5, f"Scanning {s.replace('.NS', '')} ({i + 1}/{len(symbols)})")
        frames = {tf: data[tf].get(s) for tf in need}
        if frames.get("D") is None:
            missing.append(s.replace(".NS", ""))
            continue
        su, hi = scan_symbol(s, frames, bias, scan_tfs, mode, p, min_rr)
        setups += su
        hist += hi
    setups = pd.DataFrame(setups)
    if not setups.empty:
        setups = setups.sort_values(["Score", "RR"], ascending=False).reset_index(drop=True)
    return dict(setups=setups, history=pd.DataFrame(hist), bias=bias, weekly=tw, daily=td,
                missing=missing, need=need, symbols=full, scan_tfs=list(scan_tfs),
                time=pd.Timestamp.now().strftime("%d-%b-%Y %H:%M:%S"))


def pattern_stats(hist):
    """Which TF/pattern breaks most and pays best (from the replayed touches)."""
    if hist is None or hist.empty:
        return pd.DataFrame()
    g = hist.groupby(["TF", "Pattern"])
    out = g.agg(Zones=("Symbol", "size"), Broken=("Lifecycle", lambda s: (s == "BROKEN").sum()),
                Profitable=("Outcome", lambda s: (s == "PROFITABLE").sum()),
                Touches=("Touches", "sum"), Wins=("Wins", "sum"), Losses=("Losses", "sum"),
                Closed=("Closed", "sum"), SumR=("SumR", "sum")).reset_index()
    out["Break%"] = (out["Broken"] / out["Zones"] * 100).round(1)
    out["Profitable%"] = (out["Profitable"] / out["Zones"] * 100).round(1)
    out["WinRate%"] = (out["Wins"] / out["Closed"].replace(0, np.nan) * 100).round(1)
    out["AvgR"] = (out["SumR"] / out["Closed"].replace(0, np.nan)).round(2)
    return out.drop(columns=["SumR"])


# --------------------------------------------------------------------------- #
# Streamlit app
# --------------------------------------------------------------------------- #
RULES_TEXT = """
**What the scanner does (GTF-style supply & demand)**

1. **Zone = leg-in + base + leg-out.** Demand: DBR / RBR. Supply: RBD / DBD. Proximal = nearest edge to price
   (body of the base), distal = far edge (stop-loss side).
2. **Exception marking (Exc = Y).** If the leg-in wick goes beyond the base, the distal line moves to the leg-in wick extreme.
3. **Follow-through (+FT).** Two strong leg-out candles in a row count as one strong leg-out.
4. **Gap zones (GAP)** and **Flip zones (FLIP)** (a broken zone becomes the opposite zone).
5. **Fresh vs tested.** Fresh zones score highest. A zone is **BROKEN** when a candle *closes* beyond the distal line.
6. **Top-down.** Nifty bias (weekly + daily), higher-timeframe trend, and higher-timeframe zones that overlap the setup.
7. **Trade plan.** Entry at proximal, SL beyond distal, target = nearest opposite zone (else 3R). Quantity from your risk %.

**Strategy modes**
- **GTF (strict):** fresh zone + with the market direction + higher-TF trend + higher-TF zone overlap + RR >= 3 + score >= 60.
- **Top-down:** market direction and (higher-TF trend or higher-TF zone).
- **All zones:** every valid zone near price.

**Entry styles**
- **Aggressive:** limit order at the proximal line.
- **Conservative:** only zones where price already touched and bounced; entry at market.
- **Dynamic:** aggressive for fresh zones with higher-TF zone overlap, otherwise conservative.

**Zone Outcome (from replaying every earlier touch as a trade)**
- PROFITABLE: a touch reached the backtest target before the SL | HELD: survived, no target
- SWEPT: wicked through the SL area but never closed beyond | TESTING: price is in the zone now | BROKEN: closed beyond distal

*The mode names and the exact rules here are my rule-based version built from GTF's free course material and
public descriptions. GTF's own paid tools may mark zones differently. Educational use only, not advice.*
"""


def run_ui():
    import streamlit as st

    st.set_page_config(page_title="Zone Scanner 3.0", page_icon="📊", layout="wide")
    st.title("📊 Zone Scanner 3.0 - GTF-style Supply & Demand")

    @st.cache_data(ttl=900, show_spinner=False)
    def cached_load(symbols, tf):
        return download(list(symbols), **TF_CONFIG[tf])

    def loader(syms, tf):
        return cached_load(tuple(syms), tf)

    # ---------------- sidebar ---------------- #
    with st.sidebar:
        st.header("Stocks")
        uni = st.selectbox("Universe", ["Nifty 50", "Nifty Next 50", "Nifty 50 + Next 50", "My list only"])
        base = {"Nifty 50": NIFTY50, "Nifty Next 50": NEXT50,
                "Nifty 50 + Next 50": NIFTY50 + NEXT50, "My list only": []}[uni]
        picked = st.multiselect("Stocks to scan (remove any you don't want)", base, default=base, key=f"pick_{uni}")
        try:
            saved = st.query_params.get("w", "")
        except Exception:
            saved = ""
        extra = st.text_area("My own symbols (comma / space / new line, no .NS)",
                             value=saved.replace(",", ", "), placeholder="PAYTM, IDEA, M&M")
        if st.button("💾 Save my symbols in the page link", use_container_width=True):
            try:
                st.query_params["w"] = ",".join(parse_symbols(extra))
                st.success("Saved in the link. Now bookmark this page or Add to Home screen.")
            except Exception:
                st.warning("Could not save in the link on this version of Streamlit.")
        up = st.file_uploader("...or upload a .txt list (one symbol per line)", type=["txt"])
        extra_syms = parse_symbols(extra) + (parse_symbols(up.getvalue().decode("utf-8", "ignore")) if up else [])
        symbols = [norm(s) for s in dict.fromkeys(picked + extra_syms)]
        st.caption(f"{len(symbols)} stocks selected")

        st.header("Strategy")
        mode = st.radio("Mode", ["gtf", "topdown", "standard"], horizontal=True,
                        format_func=lambda m: {"gtf": "GTF strict", "topdown": "Top-down", "standard": "All zones"}[m],
                        help="GTF strict = fresh zone + market direction + higher-TF trend and zone overlap + RR>=3")
        entry_mode = st.radio("Entry style", ["aggressive", "conservative", "dynamic"], horizontal=True,
                              format_func=str.capitalize,
                              help="Aggressive = limit at zone. Conservative = wait for a bounce. Dynamic = mix.")
        tfs = st.multiselect("Timeframes to scan", list("MWDH"), default=["D", "W"],
                             format_func=lambda t: {"M": "Monthly", "W": "Weekly", "D": "Daily", "H": "1 Hour"}[t])
        min_rr = st.slider("Min RR", 1.0, 5.0, 2.0, 0.5)
        max_tests = st.slider("Max retests allowed", 0, 5, 1)

        with st.expander("More rules"):
            exception_marking = st.checkbox("Exception marking (leg-in wick)", True)
            use_ft = st.checkbox("Follow-through leg-outs", True)
            use_gaps = st.checkbox("Gap zones", True)
            use_flips = st.checkbox("Flip zones (broken -> opposite)", True)
            test_rr = st.slider("Backtest target (x risk) for zone win-rate", 1.0, 5.0, 2.0, 0.5)

        st.header("My money")
        capital = st.number_input("Capital (Rs)", 10000, 100000000, 100000, 10000)
        risk_pct = st.number_input("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)

        st.header("Refresh")
        go_scan = st.button("🔄 Refresh & Scan", type="primary", use_container_width=True,
                            help="Clears cached prices, downloads fresh candles for every selected stock and rescans")
        auto = st.checkbox("Auto-refresh")
        mins = st.number_input("every (minutes)", 1, 240, 15, disabled=not auto)

    if st.session_state.pop("_auto_due", False):
        go_scan = True

    # ---------------- scan ---------------- #
    if go_scan or "res" not in st.session_state:
        if not symbols or not tfs:
            st.warning("Select at least one stock and one timeframe.")
            st.stop()
        if go_scan:
            st.cache_data.clear()
        p = dict(P, max_tests=max_tests, use_gaps=use_gaps, use_flips=use_flips, test_rr=test_rr,
                 exception_marking=exception_marking, use_followthrough=use_ft, entry_mode=entry_mode)
        bar = st.progress(0.0, text="Starting ...")
        try:
            st.session_state["res"] = run_scan(symbols, tfs, mode, p, min_rr, loader=loader,
                                               progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
            st.session_state["p"] = p
            st.session_state["mode"] = mode
        except Exception as e:  # network / yfinance problems
            bar.empty()
            st.error(f"Scan failed: {e}")
            st.stop()
        bar.empty()

    res = st.session_state["res"]
    setups, hist = res["setups"], res["history"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Market bias (Nifty 50)", res["bias"], f"W:{res['weekly']} | D:{res['daily']}", delta_color="off")
    c2.metric("Setups", 0 if setups.empty else len(setups))
    c3.metric("Zones analysed", len(hist))
    c4.metric("Last scan", res["time"][-8:], res["time"][:11], delta_color="off")
    if res["missing"]:
        st.caption("No data for: " + ", ".join(res["missing"]) + " (renamed / delisted / Yahoo gap)")

    t_set, t_hist, t_stat, t_chart, t_rules = st.tabs(
        ["🎯 Setups", "📜 Zone history", "📈 Pattern stats", "🕯 Chart", "📘 Rules"])

    with t_set:
        if setups.empty:
            st.info("No setups matched. Try mode = All zones or Top-down, entry style = Aggressive, "
                    "lower Min RR, or add the Weekly timeframe.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            dir_f = f1.selectbox("Direction", ["Both", "LONG", "SHORT"])
            st_f = f2.multiselect("Status", ["INSIDE", "REACTING", "APPROACHING"],
                                  default=["INSIDE", "REACTING", "APPROACHING"])
            gr_f = f3.multiselect("Grade", ["A", "B", "C"], default=["A", "B", "C"])
            fresh_only = f4.checkbox("Fresh zones only")
            v = setups[setups["Status"].isin(st_f) & setups["Grade"].isin(gr_f)].copy()
            if dir_f != "Both":
                v = v[v["Dir"] == dir_f]
            if fresh_only:
                v = v[v["Fresh"] == "Y"]
            # position size from capital and risk %
            per_share = (v["Entry"] - v["SL"]).abs().replace(0, np.nan)
            qty = (capital * risk_pct / 100 / per_share).fillna(0).astype(int)
            v.insert(v.columns.get_loc("RR") + 1, "Qty", qty)
            v.insert(v.columns.get_loc("Qty") + 1, "Capital", (qty * v["Entry"]).round(0).astype(int))
            show_bd = st.checkbox("Show score breakdown")
            if not show_bd:
                v = v.drop(columns=["Breakdown"])
            st.dataframe(v, use_container_width=True, hide_index=True)
            st.download_button("⬇ Download setups CSV", v.to_csv(index=False), "zone_setups.csv", "text/csv")
            st.caption(f"Qty = (Rs {capital:,} x {risk_pct}% risk) / (Entry - SL). Entry = zone proximal (limit) or "
                       "CMP for conservative | SL = beyond distal + buffer | Outcome/WinRate/AvgR = how this zone "
                       "behaved on earlier touches | Checklist shows which GTF-style conditions pass")

    with t_hist:
        if hist.empty:
            st.info("Nothing to show yet.")
        else:
            h1, h2, h3, h4 = st.columns(4)
            oc = h1.multiselect("Outcome", sorted(hist["Outcome"].unique()), default=sorted(hist["Outcome"].unique()))
            kd = h2.selectbox("Side", ["Both", "LONG", "SHORT"], key="hk")
            tfh = h3.multiselect("TF", sorted(hist["TF"].unique()), default=sorted(hist["TF"].unique()))
            q = h4.text_input("Symbol contains").upper()
            v = hist[hist["Outcome"].isin(oc) & hist["TF"].isin(tfh)]
            if kd != "Both":
                v = v[v["Dir"] == kd]
            if q:
                v = v[v["Symbol"].str.contains(q, regex=False)]
            st.dataframe(v.drop(columns=["Closed", "SumR"]), use_container_width=True, hide_index=True)
            st.download_button("⬇ Download zone history CSV", v.to_csv(index=False), "zone_history.csv", "text/csv")
            st.caption("BROKEN = a candle closed beyond the distal line | PROFITABLE = a touch reached the backtest "
                       "target before the SL | HELD = survived, no target | SWEPT = wicked through, never closed "
                       "beyond | TESTING = price is in the zone now")

    with t_stat:
        ps = pattern_stats(hist)
        if ps.empty:
            st.info("Nothing to show yet.")
        else:
            st.dataframe(ps, use_container_width=True, hide_index=True)
            tot_c = int(ps["Closed"].sum())
            if tot_c:
                st.caption(f"All zones: {tot_c} closed touches | win-rate "
                           f"{ps['Wins'].sum() / tot_c * 100:.1f}% (target {st.session_state['p']['test_rr']}R)")

    with t_chart:
        cc1, cc2, cc3 = st.columns(3)
        names = [s.replace(".NS", "") for s in res["symbols"]
                 if s != INDEX_SYMBOL and s.replace(".NS", "") not in res["missing"]]
        sym = cc1.selectbox("Stock", names)
        ctf = cc2.selectbox("Timeframe", res["need"], index=res["need"].index("D") if "D" in res["need"] else 0)
        bars = cc3.slider("Candles", 60, 500, 200, 20)
        cc4, cc5 = st.columns(2)
        show_broken = cc4.checkbox("Show broken zones")
        overlay = cc5.checkbox("Show weekly / monthly zones on this chart", True)
        if sym:
            plot_chart(st, sym, ctf, bars, show_broken, overlay, res, loader)

    with t_rules:
        st.markdown(RULES_TEXT)

    if auto:
        time.sleep(int(mins) * 60)
        st.session_state["_auto_due"] = True
        st.rerun()


def plot_chart(st, sym, tf, bars, show_broken, overlay, res, loader):
    import plotly.graph_objects as go
    key = sym + ".NS" if sym + ".NS" in res["symbols"] else sym
    df = loader(res["symbols"], tf).get(key)
    if df is None or len(df) < 40:
        st.warning("Not enough data.")
        return
    p = st.session_state["p"]
    zones = find_zones(df, tf, p)
    d = df.iloc[-bars:]
    fmt = "%d-%b-%y %H:%M" if tf == "H" else "%d-%b-%y"
    labels = list(d.index.strftime(fmt))
    pos = {t: lab for t, lab in zip(d.index, labels)}
    fig = go.Figure(go.Candlestick(x=labels, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                   name=sym, increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    for z in zones:
        end_t = z.broken_on if z.broken_on is not None else d.index[-1]
        if end_t < d.index[0] or (z.state == "BROKEN" and not show_broken):
            continue
        x0 = pos.get(z.formed, labels[0]) if z.formed >= d.index[0] else labels[0]
        x1 = pos.get(end_t, labels[-1])
        base_col = "0,170,90" if z.kind == "DEMAND" else "220,50,50"
        if z.state == "BROKEN":
            fill, line = "rgba(130,130,130,0.12)", dict(color="gray", width=1, dash="dash")
        else:
            fill = f"rgba({base_col},{0.28 if z.state == 'FRESH' else 0.15})"
            line = dict(color=f"rgb({base_col})", width=1, dash="dot" if z.pattern == "FLIP" else "solid")
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=min(z.proximal, z.distal), y1=max(z.proximal, z.distal),
                      fillcolor=fill, line=line, layer="below")
        fig.add_annotation(x=x0, y=max(z.proximal, z.distal), xanchor="left", yanchor="bottom", showarrow=False,
                           font=dict(size=9, color="gray"),
                           text=f"{z.pattern}{'*' if z.exception else ''} {z.outcome}"
                                + (f" {z.win_rate:.0f}%" if z.closed else ""))
    if overlay:                                  # higher-timeframe zones on the lower-timeframe chart
        y_lo, y_hi = float(d["Low"].min()), float(d["High"].max())
        for htf in HTF_OF[tf]:
            try:
                hdf = loader(res["symbols"], htf).get(key)
            except Exception:
                continue
            if hdf is None or len(hdf) < 40:
                continue
            for hz in find_zones(hdf, htf, p):
                lo_, hi_ = min(hz.proximal, hz.distal), max(hz.proximal, hz.distal)
                if hz.state == "BROKEN" or hi_ < y_lo or lo_ > y_hi:
                    continue
                col = "0,170,90" if hz.kind == "DEMAND" else "220,50,50"
                fig.add_shape(type="rect", x0=labels[0], x1=labels[-1], y0=lo_, y1=hi_,
                              fillcolor="rgba(0,0,0,0)", line=dict(color=f"rgb({col})", width=2, dash="dash"),
                              layer="below")
                fig.add_annotation(x=labels[-1], y=hi_, xanchor="right", yanchor="bottom", showarrow=False,
                                   font=dict(size=9, color=f"rgb({col})"),
                                   text=f"{htf} {hz.kind} {hz.pattern} {hz.state}")
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"{sym} - {tf}  (solid = fresh, light = tested, grey dashed = broken, dotted = flip, "
                            f"thick dashed = higher-TF zone, * = exception marking)")
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cli(argv=None):
    ap = argparse.ArgumentParser(description="NSE demand/supply zone scanner 3.0 (GTF-style, top-down)")
    ap.add_argument("--symbols", nargs="*", help="symbols without .NS")
    ap.add_argument("--symbols-file", help="text file, one symbol per line")
    ap.add_argument("--tf", default="D,W", help="timeframes to scan: any of M,W,D,H (default D,W)")
    ap.add_argument("--mode", choices=["gtf", "topdown", "standard"], default="topdown")
    ap.add_argument("--entry", choices=["aggressive", "conservative", "dynamic"], default="aggressive")
    ap.add_argument("--status", default="APPROACHING,REACTING,INSIDE")
    ap.add_argument("--dir", choices=["both", "long", "short"], default="both")
    ap.add_argument("--min-rr", type=float, default=2.0)
    ap.add_argument("--max-tests", type=int, default=P["max_tests"])
    ap.add_argument("--test-rr", type=float, default=P["test_rr"], help="backtest target (x risk)")
    ap.add_argument("--no-gaps", action="store_true")
    ap.add_argument("--no-flips", action="store_true")
    ap.add_argument("--no-exception", action="store_true", help="turn off exception marking")
    ap.add_argument("--no-ft", action="store_true", help="turn off follow-through leg-outs")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default="zone_scan.csv")
    ap.add_argument("--history-out", default="zone_history.csv")
    args = ap.parse_args(argv)

    p = dict(P, max_tests=args.max_tests, test_rr=args.test_rr, use_gaps=not args.no_gaps,
             use_flips=not args.no_flips, exception_marking=not args.no_exception,
             use_followthrough=not args.no_ft, entry_mode=args.entry)
    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [x.strip() for x in f if x.strip() and not x.startswith("#")]
    else:
        syms = args.symbols or NIFTY50
    syms = [norm(s) for s in syms]
    scan_tfs = [t.strip().upper() for t in args.tf.split(",") if t.strip()]
    bad = [t for t in scan_tfs if t not in TF_CONFIG]
    if bad:
        sys.exit(f"Unknown timeframe(s): {bad}. Use M, W, D, H")

    res = run_scan(syms, scan_tfs, args.mode, p, args.min_rr,
                   progress=lambda f, t: print(f"\r{t:<70}", end="", flush=True))
    print()
    print(f"\nMARKET BIAS (Nifty 50): {res['bias']}   [weekly: {res['weekly']} | daily: {res['daily']}]")
    if res["missing"]:
        print(f"No data for: {', '.join(res['missing'])}")
    hist = res["history"]
    if not hist.empty:
        hist.to_csv(args.history_out, index=False)
        print(f"Zone history ({len(hist)} zones incl. broken/profitable) saved to {args.history_out}")
        print("\nPATTERN STATS\n" + pattern_stats(hist).to_string(index=False))

    s = res["setups"]
    if s.empty:
        print("\nNo setups matched. Try --mode standard, lower --min-rr, or add --tf W.")
        return
    s = s[s["Status"].isin([x.strip().upper() for x in args.status.split(",")])]
    if args.dir != "both":
        s = s[s["Dir"] == args.dir.upper()]
    s.to_csv(args.out, index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    print(f"\n{len(s)} setups (top {min(args.top, len(s))} by score) - saved to {args.out}\n")
    print(s.drop(columns=["Breakdown"]).head(args.top).to_string(index=False))


def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        run_ui()
    else:
        cli()
