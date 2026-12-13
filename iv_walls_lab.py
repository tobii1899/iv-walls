#!/usr/bin/env python3
"""
IV WALLS LAB
============
Du gibst Dateien mit Daten rein (z.B. von ThetaData oder aus deinem Collector),
das Tool
  1. berechnet daraus IV-Wall-Kandidaten (mehrere Methoden),
  2. vergleicht sie optional mit den ECHTEN Walls und findet die passende Formel,
  3. testet, ob die Walls "funktionieren", und gibt eine Ampel-Bewertung aus.

Eingabe (alle Spaltennamen werden automatisch erkannt, auch .csv.gz / .parquet,
Ordner und Wildcards sind erlaubt):

  --options   Options-Snapshots NACH Börsenschluss, mehrere Tage (Pflicht)
              Spalten: Datum, Verfall, Strike, Call/Put, Bid, Ask (oder Last/Close),
              optional implied_vol. Beispiele: ThetaData-EOD-Export oder
              data/options/SPY/*.csv.gz aus dem Collector.
  --prices    Tageskerzen des Underlyings (SPY): date, open, high, low, close
  --intraday  1-Minuten-Kerzen des Underlyings (optional, für den Trade-Test)
  --real      Datei mit echten Walls: date, upper1, lower1 (opt. upper2, lower2)

Start:
  python iv_walls_lab.py --demo
  python iv_walls_lab.py --options data/options/SPY --prices data/daily/SPY.csv \
                         --intraday data/prices_1m/SPY --real real_walls.csv
"""
import argparse
import glob
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ET = "America/New_York"
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)  # 0.7979: Straddle ~ 0.8 * Sigma


# ============================================================================
# Hilfsfunktionen: Dateien lesen und Spalten erkennen
# ============================================================================
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def expand(paths):
    out = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            for pat in ("*.csv", "*.csv.gz", "*.parquet"):
                out += sorted(pp.rglob(pat))
        elif any(ch in str(p) for ch in "*?["):
            out += [Path(x) for x in sorted(glob.glob(str(p), recursive=True))]
        else:
            out.append(pp)
    out = [p for p in out if p.exists()]
    if not out:
        raise FileNotFoundError(f"Keine Dateien gefunden für: {paths}")
    return out


def read_any(path) -> pd.DataFrame:
    p = str(path)
    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def pick(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def _parse_dt(s: pd.Series) -> pd.Series:
    """Zeitstempel einlesen; gemischte Zeitzonen (Sommer-/Winterzeit) werden über UTC vereinheitlicht."""
    try:
        t = pd.to_datetime(s, errors="coerce")
        if pd.api.types.is_datetime64_any_dtype(t):
            return t
    except (ValueError, TypeError):
        pass
    return pd.to_datetime(s, errors="coerce", utc=True)


def to_date(s: pd.Series) -> pd.Series:
    """Datum erkennen: 20261203 (Zahl), '2026-12-03', Zeitstempel mit Zeitzone ..."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    t = _parse_dt(s)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(ET).dt.tz_localize(None)
    return t.dt.normalize()


def to_et(s: pd.Series) -> pd.Series:
    t = _parse_dt(s)
    if getattr(t.dt, "tz", None) is None:
        return t.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT")
    return t.dt.tz_convert(ET)


OPT_ALIASES = {
    "date": ["date", "trade_date", "quote_date", "snapshot_date", "snapshot_utc", "created", "timestamp"],
    "expiry": ["expiry", "expiration", "expiration_date", "expire_date", "exp"],
    "strike": ["strike", "strike_price"],
    "right": ["right", "type", "cp", "call_put", "option_type", "putcall"],
    "bid": ["bid"],
    "ask": ["ask"],
    "last": ["close", "last", "lastprice", "price", "mark"],
    "iv": ["implied_vol", "implied_volatility", "impliedvolatility", "iv"],
}


def load_options(paths) -> pd.DataFrame:
    frames = []
    for f in expand(paths):
        df = read_any(f)
        col = {k: pick(df, v) for k, v in OPT_ALIASES.items()}
        for need in ("expiry", "strike", "right"):
            if col[need] is None:
                raise ValueError(f"{f.name}: Spalte für '{need}' nicht gefunden. Vorhanden: {list(df.columns)}")
        out = pd.DataFrame()
        if col["date"] is not None:
            out["date"] = to_date(df[col["date"]])
        else:
            m = re.search(r"(\d{4}-\d{2}-\d{2})", f.name)
            if not m:
                raise ValueError(f"{f.name}: kein Datum in den Spalten und nicht im Dateinamen (YYYY-MM-DD).")
            out["date"] = pd.Timestamp(m.group(1))
        out["expiry"] = to_date(df[col["expiry"]])
        out["strike"] = pd.to_numeric(df[col["strike"]], errors="coerce")
        out["right"] = df[col["right"]].astype(str).str.upper().str[0]
        bid = pd.to_numeric(df[col["bid"]], errors="coerce") if col["bid"] else np.nan
        ask = pd.to_numeric(df[col["ask"]], errors="coerce") if col["ask"] else np.nan
        last = pd.to_numeric(df[col["last"]], errors="coerce") if col["last"] else np.nan
        out["mid"] = np.where((bid > 0) & (ask > 0), (bid + ask) / 2.0, last)
        if col["iv"]:
            out["iv"] = pd.to_numeric(df[col["iv"]], errors="coerce")
        frames.append(out)
    opt = pd.concat(frames, ignore_index=True)
    opt = opt.dropna(subset=["date", "expiry", "strike", "mid"])
    opt = opt[(opt["mid"] > 0) & opt["right"].isin(["C", "P"])]
    if "iv" in opt.columns and opt["iv"].median() > 3:
        opt["iv"] = opt["iv"] / 100.0
    return opt


def load_daily(paths) -> pd.DataFrame:
    frames = []
    for f in expand(paths):
        df = read_any(f)
        dc = pick(df, ["date", "datetime", "timestamp", "time", "index"])
        cols = {k: pick(df, v) for k, v in {"open": ["open", "o"], "high": ["high", "h"],
                                           "low": ["low", "l"], "close": ["close", "c", "adj close"]}.items()}
        if dc is None or any(v is None for v in cols.values()):
            raise ValueError(f"{f.name}: braucht date/open/high/low/close. Vorhanden: {list(df.columns)}")
        out = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce") for k, v in cols.items()})
        out.index = to_date(df[dc])
        frames.append(out)
    d = pd.concat(frames).dropna()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d.index.name = "date"
    return d


def load_intraday(paths, session="rth") -> pd.DataFrame:
    frames = []
    for f in expand(paths):
        df = read_any(f)
        tcol = pick(df, ["ts_utc", "timestamp", "datetime", "time", "date_time"])
        if tcol is not None:
            ts = to_et(df[tcol])
        elif "date" in df.columns and "ms_of_day" in df.columns:  # ThetaData-Format
            ts = (to_date(df["date"]) + pd.to_timedelta(df["ms_of_day"], unit="ms")).dt.tz_localize(
                ET, ambiguous="NaT", nonexistent="NaT")
        else:
            raise ValueError(f"{f.name}: keine Zeitspalte gefunden. Vorhanden: {list(df.columns)}")
        out = pd.DataFrame({k: pd.to_numeric(df[k], errors="coerce") for k in ("open", "high", "low", "close")})
        out.index = pd.DatetimeIndex(ts)
        frames.append(out[out.index.notna()])
    b = pd.concat(frames).dropna()
    b = b[~b.index.duplicated(keep="last")].sort_index()
    if session == "rth":
        b = b.between_time("09:30", "15:59")
    return b


def daily_from_intraday(b: pd.DataFrame) -> pd.DataFrame:
    day = b.index.tz_localize(None).normalize()
    g = b.groupby(day)
    d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(),
                      "low": g["low"].min(), "close": g["close"].last()})
    d.index.name = "date"
    return d


# ============================================================================
# Schritt 1: Merkmale pro Tag aus der Optionskette
# ============================================================================
def atm_values(ge: pd.DataFrame, spot: float):
    c = ge[ge.right == "C"].groupby("strike")["mid"].mean()
    p = ge[ge.right == "P"].groupby("strike")["mid"].mean()
    common = c.index.intersection(p.index).sort_values()
    if len(common) < 2:
        return None
    st = c.loc[common] + p.loc[common]
    below, above = common[common <= spot], common[common >= spot]
    if len(below) == 0 or len(above) == 0:
        return None
    k0, k1 = below.max(), above.min()
    if k0 == k1:
        straddle = float(st.loc[k0])
    else:
        w = (spot - k0) / (k1 - k0)
        straddle = float(st.loc[k0] * (1 - w) + st.loc[k1] * w)
    iv = np.nan
    if "iv" in ge.columns:
        v = ge[ge.strike.isin([k0, k1])]["iv"].dropna()
        v = v[v > 0.01]
        if len(v):
            iv = float(v.mean())
    return straddle, iv


def build_features(opt: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    closes = daily["close"]
    rv20 = np.log(closes).diff().rolling(20).std()
    rows = {}
    for d, g in opt.groupby("date"):
        if d not in closes.index:
            continue
        spot = float(closes.loc[d])
        exps = sorted(e for e in g["expiry"].unique() if e > d)
        if not exps:
            continue
        e = pd.Timestamp(exps[0])
        res = atm_values(g[g.expiry == e], spot)
        if res is None:
            continue
        straddle, iv = res
        n = max(int(np.busday_count(d.date(), e.date())), 1)
        em_abs = straddle / math.sqrt(n)
        em_sig = em_abs / SQRT_2_OVER_PI
        em_iv = spot * iv / math.sqrt(252.0) if not np.isnan(iv) else em_sig
        em_rv = spot * rv20.loc[d] if not np.isnan(rv20.loc[d]) else np.nan
        rows[d] = dict(spot=spot, expiry=e.date().isoformat(), n_days=n, straddle=straddle, iv=iv,
                       straddle_abs=em_abs, straddle_sigma=em_sig, iv_based=em_iv, rv20=em_rv,
                       blend50=0.5 * em_iv + 0.5 * em_rv if not np.isnan(em_rv) else np.nan)
    feat = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    feat.index.name = "date"
    return feat


METHODS = ["straddle_abs", "straddle_sigma", "iv_based", "rv20", "blend50"]


# ============================================================================
# Schritt 2: Vergleich mit den echten Walls (Formel finden)
# ============================================================================
def load_real(path) -> pd.DataFrame:
    df = read_any(path)
    dc = pick(df, ["date", "session", "day"])
    if dc is None:
        raise ValueError("Echte-Walls-Datei braucht eine Spalte 'date'.")
    df["date"] = to_date(df[dc])
    keep = [c for c in ("upper1", "lower1", "upper2", "lower2") if c in df.columns]
    if not keep:
        raise ValueError("Echte-Walls-Datei braucht mindestens die Spalten upper1 und lower1.")
    return df.set_index("date")[keep].apply(pd.to_numeric, errors="coerce").sort_index()


def fit_real(feat, daily, real, mode, fut_daily):
    dates = daily.index
    rows = []
    for sdate, r in real.iterrows():
        if mode == "session":
            pos = dates.searchsorted(sdate)
            if pos == 0 or pos >= len(dates) or dates[pos] != sdate:
                continue
            d = dates[pos - 1]
        else:
            d = sdate
        if d not in feat.index:
            continue
        spot = feat.at[d, "spot"]
        ratio = 1.0
        if fut_daily is not None and d in fut_daily.index:
            ratio = float(fut_daily.at[d, "close"]) / spot
        rows.append((d, spot, {c: r[c] / ratio for c in real.columns}))
    if len(rows) < 5:
        return None, len(rows)

    f = feat.copy()
    if f["rv20"].notna().any():
        for w in np.arange(0.0, 1.01, 0.1):
            f[f"blend_w{w:.1f}"] = w * f["iv_based"] + (1 - w) * f["rv20"]
    methods = [m for m in f.columns if m in METHODS or m.startswith("blend_w")]
    out = []
    for m in methods:
        for lvl in (1, 2):
            ratios = []
            for d, spot, lv in rows:
                em = f.at[d, m]
                if np.isnan(em) or em <= 0:
                    continue
                for side in ("upper", "lower"):
                    col = f"{side}{lvl}"
                    if col in lv and not np.isnan(lv[col]):
                        dist = (lv[col] - spot) if side == "upper" else (spot - lv[col])
                        if dist > 0:
                            ratios.append(dist / em)
            if len(ratios) >= 5:
                a = np.array(ratios)
                out.append(dict(method=m, level=lvl, n=len(a), k_median=float(np.median(a)),
                                cv_pct=float(a.std() / a.mean() * 100.0)))
    return pd.DataFrame(out), len(rows)


# ============================================================================
# Schritt 3a: Tages-Test (braucht nur Tageskerzen)
# ============================================================================
def session_pairs(feat, daily):
    dates = list(daily.index)
    pos = {d: i for i, d in enumerate(dates)}
    pairs = []
    for d in feat.index:
        i = pos.get(d)
        if i is not None and i + 1 < len(dates):
            pairs.append((d, dates[i + 1]))
    return pairs


def daily_stats(feat, daily, method, ks):
    pairs = session_pairs(feat, daily)
    rows = []
    for i, k in enumerate(ks, start=1):
        for side in ("upper", "lower"):
            n = touch = rej = brk = 0
            base = []
            for d, s in pairs:
                em = feat.at[d, method]
                if np.isnan(em):
                    continue
                spot, bar = feat.at[d, "spot"], daily.loc[s]
                dist = k * em
                lvl = spot + dist if side == "upper" else spot - dist
                n += 1
                base.append(2.0 * (1.0 - norm_cdf(dist / feat.at[d, "straddle_sigma"])))
                hit = bar["high"] >= lvl if side == "upper" else bar["low"] <= lvl
                if hit:
                    touch += 1
                    inside = bar["close"] < lvl if side == "upper" else bar["close"] > lvl
                    rej += int(inside)
                    brk += int(not inside)
            if n == 0:
                continue
            rr = rej / touch if touch else np.nan
            z = (rr - 0.5) / math.sqrt(0.25 / touch) if touch else np.nan
            rows.append(dict(level=f"{side}{i}", days=n, touch_pct=100 * touch / n,
                             random_walk_touch_pct=100 * float(np.mean(base)), touches=touch,
                             rejection_pct=100 * rr if touch else np.nan,
                             breakout_pct=100 * brk / touch if touch else np.nan, z_vs_50pct=z))
    return pd.DataFrame(rows)


# ============================================================================
# Schritt 3b: Trade-Simulation mit 1-Minuten-Daten
# ============================================================================
def build_sessions(feat, daily, bars, method):
    by_day = {d: g for d, g in bars.groupby(bars.index.tz_localize(None).normalize())}
    sessions = []
    for d, s in session_pairs(feat, daily):
        g = by_day.get(s)
        em = feat.at[d, method]
        if g is None or len(g) < 30 or np.isnan(em):
            continue
        sessions.append(dict(d=d, s=s, spot=feat.at[d, "spot"], em=em, o=g["open"].to_numpy(),
                             h=g["high"].to_numpy(), l=g["low"].to_numpy(), c=g["close"].to_numpy()))
    return sessions


def sim_trade(side, level, stop_dist, rr, mode, o, h, l, c, cost):
    """side=-1: Short an oberer Wall, side=+1: Long an unterer Wall. Rückgabe: R (netto) oder None."""
    touched = (h >= level) if side == -1 else (l <= level)
    if not touched.any():
        return None
    idx = int(np.argmax(touched))
    stop = level - side * stop_dist
    if mode == "limit":
        # Öffnet die Kerze schon hinter der Wall, wird die Limit-Order zum besseren Eröffnungskurs gefüllt
        entry = max(level, o[idx]) if side == -1 else min(level, o[idx])
        start = idx
    else:  # confirm: Docht durch die Wall, Schluss wieder davor
        entry = None
        for j in range(idx, len(c)):
            t = h[j] >= level if side == -1 else l[j] <= level
            inside = c[j] < level if side == -1 else c[j] > level
            if t and inside:
                entry, start = c[j], j + 1
                break
        if entry is None:
            return None
    risk = side * (entry - stop)
    if risk <= 0:
        return None
    target = entry + side * rr * risk
    r = None
    for j in range(start, len(c)):
        stopped = (l[j] <= stop) if side == 1 else (h[j] >= stop)
        if stopped:
            r = -1.0
            break
        if mode == "limit" and j == idx:
            continue  # in der Einstiegskerze Ziel nicht prüfen (Reihenfolge unbekannt)
        if (h[j] >= target) if side == 1 else (l[j] <= target):
            r = rr
            break
    if r is None:
        last = c[-1]
        r = side * (last - entry) / risk
    return r - cost / risk


def simulate(sessions, ks, rr, a, em_override=None):
    rows = []
    for si, s in enumerate(sessions):
        em = s["em"] if em_override is None else em_override[si]
        for i, k in enumerate(ks, start=1):
            for side, name in ((-1, "upper"), (1, "lower")):
                level = s["spot"] - side * k * em
                r = sim_trade(side, level, a.stop_em * em, rr, a.entry, s["o"], s["h"], s["l"], s["c"], a.cost)
                if r is not None:
                    rows.append((s["s"], f"{name}{i}", r))
    return pd.DataFrame(rows, columns=["date", "level", "R"])


def trade_stats(R):
    R = np.asarray(R, dtype=float)
    if len(R) == 0:
        return dict(trades=0, win_pct=np.nan, avg_R=np.nan, total_R=0.0, profit_factor=np.nan, max_dd_R=0.0)
    gains, losses = R[R > 0].sum(), -R[R < 0].sum()
    eq = np.cumsum(R)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    return dict(trades=len(R), win_pct=100 * float((R > 0).mean()), avg_R=float(R.mean()),
                total_R=float(R.sum()), profit_factor=float(gains / losses) if losses > 0 else np.inf,
                max_dd_R=dd)


def boot_ci(R, rng, n=2000):
    R = np.asarray(R, dtype=float)
    if len(R) < 10:
        return np.nan, np.nan
    m = rng.choice(R, size=(n, len(R)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ============================================================================
# Demo-Daten (nur zum Ausprobieren des Tools - Zufallsmarkt, KEINE echten Daten)
# ============================================================================
def make_demo(folder="demo_data", n_days=320, seed=7):
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    spot, sig = 500.0, 0.009
    daily, intr, opts, real = [], [], [], []
    for i, d in enumerate(dates):
        sig = float(np.clip(0.9 * sig + 0.1 * 0.009 + 0.0012 * rng.standard_normal(), 0.004, 0.025))
        o = spot * (1 + 0.15 * sig * rng.standard_normal())
        path = o * np.exp(np.cumsum(rng.standard_normal(390) * sig / math.sqrt(390)))
        opn = np.concatenate([[o], path[:-1]])
        wig = np.abs(rng.standard_normal(390)) * sig / math.sqrt(390) * 0.3 * path
        high, low = np.maximum(opn, path) + wig, np.minimum(opn, path) - wig
        ts = pd.date_range(f"{d.date()} 09:30", periods=390, freq="1min", tz=ET)
        intr.append(pd.DataFrame({"timestamp": ts, "open": opn, "high": high, "low": low, "close": path}))
        daily.append(dict(date=d.date(), open=o, high=high.max(), low=low.min(), close=path[-1]))
        spot = float(path[-1])

        iv_sig = sig * (1 + 0.15 * rng.standard_normal())          # vom Markt eingepreiste Tages-Sigma
        sp = max(iv_sig, 0.003) * spot                               # in Preis-Einheiten
        exp = pd.bdate_range(d + pd.Timedelta(days=1), periods=1)[0]
        for kstrike in np.round(spot) + np.arange(-15, 16):
            dd = (spot - kstrike) / sp
            call = sp * (math.exp(-dd * dd / 2) / math.sqrt(2 * math.pi) + dd * norm_cdf(dd))
            put = call - (spot - kstrike)
            for right, px in (("C", call), ("P", put)):
                px = max(px, 0.02)
                opts.append(dict(date=d.date(), expiration=exp.date(), strike=kstrike, right=right,
                                 bid=px - 0.01, ask=px + 0.01, implied_vol=iv_sig * math.sqrt(252)))
        em_abs = SQRT_2_OVER_PI * sp                                 # "echte" Walls = 1x/2x Straddle-Move
        nxt = pd.bdate_range(d + pd.Timedelta(days=1), periods=1)[0]
        real.append(dict(date=nxt.date(), upper1=spot + em_abs * (1 + 0.03 * rng.standard_normal()),
                         lower1=spot - em_abs * (1 + 0.03 * rng.standard_normal()),
                         upper2=spot + 2 * em_abs, lower2=spot - 2 * em_abs))
    pd.DataFrame(daily).to_csv(folder / "daily.csv", index=False)
    pd.concat(intr).to_csv(folder / "intraday.csv.gz", index=False)
    pd.DataFrame(opts).to_csv(folder / "options.csv.gz", index=False)
    pd.DataFrame(real).to_csv(folder / "real_walls.csv", index=False)
    return folder


# ============================================================================
# Hauptprogramm
# ============================================================================
def light(ok):
    return {"green": "🟢", "yellow": "🟡", "red": "🔴", "none": "⚪"}[ok]


def main():
    ap = argparse.ArgumentParser(description="IV Walls Lab")
    ap.add_argument("--options", nargs="+")
    ap.add_argument("--prices", nargs="+")
    ap.add_argument("--intraday", nargs="+")
    ap.add_argument("--real")
    ap.add_argument("--real-mode", choices=["session", "calc"], default="session",
                    help="session: Datum in --real = Handelstag, für den die Walls gelten (Standard)")
    ap.add_argument("--real-futures-daily", help="Tageskerzen des Futures (ES), falls --real in ES-Punkten ist")
    ap.add_argument("--method", default="auto", choices=["auto"] + METHODS)
    ap.add_argument("--k", default=None, help="Abstände in Vielfachen des Moves, z.B. 1,2")
    ap.add_argument("--entry", choices=["limit", "confirm"], default="limit")
    ap.add_argument("--stop-em", type=float, default=0.25, help="Stop-Abstand als Anteil des Moves")
    ap.add_argument("--rr", default="1,2,3,5", help="Ziele in R, z.B. 1,2,3,5")
    ap.add_argument("--rr-main", type=float, default=2.0)
    ap.add_argument("--cost", type=float, default=0.02, help="Kosten pro Trade in Preis-Einheiten (SPY: 0.02)")
    ap.add_argument("--perms", type=int, default=100, help="Zufallsvergleich (0 = aus)")
    ap.add_argument("--session", choices=["rth", "all"], default="rth")
    ap.add_argument("--out", default="iv_walls_report")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()

    if a.demo:
        f = make_demo()
        a.options, a.prices, a.intraday = [str(f / "options.csv.gz")], [str(f / "daily.csv")], [str(f / "intraday.csv.gz")]
        a.real = str(f / "real_walls.csv")
        print("DEMO-MODUS: künstliche Zufalls-Daten in ./demo_data - Ergebnisse haben keine Aussagekraft für echte Märkte.\n")
    if not a.options or not (a.prices or a.intraday):
        ap.error("Benötigt --options und (--prices oder --intraday). Zum Ausprobieren: --demo")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rep = []

    def P(text=""):
        print(text)
        rep.append(text)

    bars = load_intraday(a.intraday, a.session) if a.intraday else None
    daily = load_daily(a.prices) if a.prices else daily_from_intraday(bars)
    opt = load_options(a.options)
    sp_med = daily["close"].reindex(pd.DatetimeIndex(opt["date"].unique())).median()
    if sp_med and opt["strike"].median() / sp_med > 50:       # ThetaData: Strike in 1/10 Cent
        opt["strike"] = opt["strike"] / 1000.0
    feat = build_features(opt, daily)
    if feat.empty:
        sys.exit("Keine Tage gefunden, an denen Optionsdaten und Kursdaten zusammenpassen (Datum/Strike-Einheit prüfen).")
    feat.to_csv(out / "features.csv")

    P("# IV Walls Lab - Bericht\n")
    P(f"Tage mit Optionsdaten und Kursen: {len(feat)}  ({feat.index.min().date()} bis {feat.index.max().date()})")
    P(f"Mittlerer erwarteter Tages-Move (Straddle): {feat['straddle_abs'].mean():.2f} Punkte "
      f"= {100 * (feat['straddle_abs'] / feat['spot']).mean():.2f} % vom Kurs\n")

    # ---- Formel finden -------------------------------------------------------
    method = None if a.method == "auto" else a.method
    ks = [float(x) for x in a.k.split(",")] if a.k else None
    if a.real:
        real = load_real(a.real)
        fut = load_daily([a.real_futures_daily]) if a.real_futures_daily else None
        fit, n_used = fit_real(feat, daily, real, a.real_mode, fut)
        P("## 1. Passt eine Formel zu den echten Walls?")
        if fit is None or fit.empty:
            P(f"Nur {n_used} Tage konnten zugeordnet werden (mind. 5 nötig). Datumsmodus (--real-mode) oder Einheiten prüfen.\n")
        else:
            fit.sort_values(["level", "cv_pct"]).to_csv(out / "formula_fit.csv", index=False)
            P(f"Verglichen wurden {n_used} Tage. Pro Methode: 'k' = Abstand der echten Wall in Vielfachen des Moves; "
              f"'Streuung' = wie stark k von Tag zu Tag schwankt (klein = Formel passt).\n")
            for lvl in (1, 2):
                sub = fit[fit.level == lvl].sort_values("cv_pct").head(5)
                if sub.empty:
                    continue
                P(f"Wall {lvl} - beste Methoden:")
                P(sub.assign(k_median=sub.k_median.round(3), cv_pct=sub.cv_pct.round(1)).to_string(index=False))
                P("")
            best = fit[fit.level == 1].sort_values("cv_pct").iloc[0]
            base = fit[(fit.level == 1) & fit.method.isin(METHODS)].sort_values("cv_pct")
            use = base.iloc[0] if method is None else (base[base.method == method].iloc[0] if (base.method == method).any() else None)
            tone = "green" if best.cv_pct < 10 else "yellow" if best.cv_pct < 25 else "red"
            verdict = {"green": "Formel sehr wahrscheinlich gefunden", "yellow": "grobe Näherung",
                       "red": "keine der Methoden passt"}[tone]
            P(f"{light(tone)} Bestes Modell: **{best.method}**, k≈{best.k_median:.2f}, Streuung {best.cv_pct:.1f} % -> {verdict}\n")
            if use is not None:
                method = use.method
                if use.method != best.method:
                    P(f"Für den Test unten verwende ich die beste Basis-Methode **{use.method}** (k≈{use.k_median:.2f}, Streuung {use.cv_pct:.1f} %).\n")
                if ks is None:
                    k2 = fit[(fit.level == 2) & (fit.method == use.method)]
                    ks = [round(float(use.k_median), 2)] + ([round(float(k2.k_median.iloc[0]), 2)] if len(k2) else [])
    method = method or "straddle_abs"
    ks = ks or [1.0, 2.0]
    P(f"## 2. Test: Funktionieren die Walls?\nVerwendete Walls: Methode **{method}**, Abstände {ks} x Move\n")

    # ---- Tages-Test ------------------------------------------------------------
    ds = daily_stats(feat, daily, method, ks)
    ds.to_csv(out / "daily_stats.csv", index=False)
    P("### Tages-Test (nur Tageskerzen nötig)")
    P("Wie oft wird die Wall berührt, und dreht der Kurs danach um (Schluss wieder vor der Wall)?")
    P("Ein reiner Zufallskurs dreht in 50 % der Berührungen um - Walls sind nur interessant, wenn der Wert deutlich darüber liegt.\n")
    P(ds.round(1).to_string(index=False))
    P("")

    lights = []
    if not ds.empty:
        l1 = ds[ds.level.isin(["upper1", "lower1"])]
        touches = int(l1.touches.sum())
        wrej = float((l1.rejection_pct * l1.touches).sum() / touches) if touches else np.nan
        z = (wrej / 100 - 0.5) / math.sqrt(0.25 / touches) if touches else np.nan
        c = "none" if touches < 30 else "green" if z >= 2 else "yellow" if z >= 1 else "red"
        lights.append((c, f"Umkehr-Quote Wall 1: {wrej:.1f} % bei {touches} Berührungen (Zufall: 50 %, z={z:.1f}; z>=2 = deutlich besser)"))

    # ---- Trade-Test --------------------------------------------------------------
    rng = np.random.default_rng(42)
    trades_main = None
    if bars is not None:
        sessions = build_sessions(feat, daily, bars, method)
        P(f"### Trade-Test mit 1-Minuten-Daten ({len(sessions)} Handelstage, Einstieg: {a.entry}, "
          f"Stop {a.stop_em} x Move, Kosten {a.cost} pro Trade)")
        P("R = Gewinn in Vielfachen des Risikos. Bei Unklarheit innerhalb einer Minute zählt der Stop zuerst (konservativ).\n")
        rows = []
        for rr in [float(x) for x in a.rr.split(",")]:
            tr = simulate(sessions, ks[:1], rr, a)
            rows.append(dict(ziel_R=rr, **trade_stats(tr["R"])))
        P(pd.DataFrame(rows).round(2).to_string(index=False))
        P("")

        trades_main = simulate(sessions, ks, a.rr_main, a)
        trades_main.to_csv(out / "trades.csv", index=False)
        P(f"Aufschlüsselung je Wall (Ziel {a.rr_main}R):")
        P(pd.DataFrame([dict(wall=lv, **trade_stats(g["R"])) for lv, g in trades_main.groupby("level")]).round(2).to_string(index=False))
        P("")

        t1 = trades_main[trades_main.level.isin(["upper1", "lower1"])].sort_values("date")
        R1 = t1["R"].to_numpy()
        st = trade_stats(R1)
        lo, hi = boot_ci(R1, rng)
        c = ("none" if st["trades"] < 30 else "green" if st["trades"] >= 100 else "yellow")
        lights.append((c, f"Stichprobe: {st['trades']} Trades (ab ~100 aussagekräftig)"))
        c = ("none" if np.isnan(lo) else "green" if lo > 0 else "yellow" if st["avg_R"] > 0 else "red")
        lights.append((c, f"Durchschnitt {st['avg_R']:+.3f} R pro Trade, 95-%-Intervall [{lo:+.3f}, {hi:+.3f}] (grün = ganz über 0)"))

        if a.perms > 0 and sessions:
            ems = np.array([s["em"] for s in sessions])
            perm_avg = []
            for _ in range(a.perms):
                tr = simulate(sessions, ks[:1], a.rr_main, a, em_override=rng.permutation(ems))
                perm_avg.append(trade_stats(tr["R"])["avg_R"])
            perm_avg = np.array(perm_avg)
            pct = 100 * float((perm_avg < st["avg_R"]).mean())
            c = "none" if st["trades"] < 30 else "green" if pct >= 95 else "yellow" if pct >= 80 else "red"
            lights.append((c, f"Besser als {pct:.0f} % von {a.perms} Zufalls-Versionen (gleiche Abstände, aber vertauschte Tage; ab 95 % = die Tages-IV bringt echten Mehrwert)"))

        if len(t1) >= 40:
            cut = int(len(t1) * 0.6)
            a1, a2 = t1["R"].iloc[:cut].mean(), t1["R"].iloc[cut:].mean()
            c = "green" if a1 > 0 and a2 > 0 else "yellow" if a2 > 0 else "red"
            lights.append((c, f"Aufteilung 60/40: erster Teil {a1:+.3f} R, letzter Teil {a2:+.3f} R (beide > 0 = stabil)"))
            years = t1.groupby(pd.to_datetime(t1["date"]).dt.year)["R"].mean()
            if len(years) >= 2:
                c = "green" if (years > 0).all() else "yellow" if (years > 0).mean() >= 0.5 else "red"
                lights.append((c, "Pro Jahr: " + ", ".join(f"{y}: {v:+.2f} R" for y, v in years.items())))

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(pd.to_datetime(t1["date"]), np.cumsum(R1))
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title(f"Kumulierte R (Wall 1, Ziel {a.rr_main}R, nach Kosten)")
            fig.tight_layout()
            fig.savefig(out / "equity.png", dpi=120)
        except Exception:
            pass
    else:
        P("### Trade-Test übersprungen: keine 1-Minuten-Daten (--intraday) angegeben.\n")

    P("## 3. Gesamtbewertung")
    for c, text in lights:
        P(f"{light(c)} {text}")
    reds = sum(1 for c, _ in lights if c == "red")
    greens = sum(1 for c, _ in lights if c == "green")
    if not lights:
        P("Zu wenig Daten für eine Bewertung.")
    elif greens >= 3 and reds == 0:
        P("\nFazit: Die Walls zeigen in diesen Daten messbaren Nutzen. Als Nächstes mit mehr Daten (anderer Zeitraum) gegenprüfen und im Papier-Handel testen.")
    elif reds >= 2:
        P("\nFazit: In diesen Daten kein belegbarer Vorteil. Nicht live handeln, solange das so bleibt.")
    else:
        P("\nFazit: Gemischtes Bild. Mehr Daten sammeln, bevor du Geld einsetzt.")
    P("\nHinweis: Kein Backtest beweist zukünftige Gewinne. Bei wenigen Trades sind alle Werte unsicher.")
    (out / "report.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"\nBericht und Tabellen gespeichert in: {out}/")


if __name__ == "__main__":
    main()
