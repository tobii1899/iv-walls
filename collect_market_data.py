#!/usr/bin/env python3
"""
Market Data Collector - sammelt jeden Abend nach US-Handelsschluss Daten und
speichert sie in einem Ordner (data/), damit du später z.B. die IV-Wall-Formel
kalibrieren oder Strategien backtesten kannst.

Gespeichert wird:
  data/prices_1m/<SYMBOL>/<DATUM>.csv.gz   alle neuen 1-Minuten-Kerzen seit dem letzten Lauf
                                           (inkl. Pre-/Aftermarket, Zeit in UTC)
  data/daily/<SYMBOL>.csv                  Tageskerzen (wird mit jedem Lauf ergänzt/aktualisiert)
  data/options/<SYMBOL>/<DATUM>.csv.gz     Options-Snapshot (alle Strikes nahe am Kurs,
                                           mehrere Verfälle: Bid/Ask/Last/IV/OI/Volumen)
  data/state.json                          Merker, bis wohin 1m-Daten schon gespeichert sind
  data/_logs/<DATUM>.json                  Protokoll des Laufs (Anzahl Zeilen, Fehler)

Warum täglich: Yahoo liefert 1-Minuten-Daten nur für die letzten ~7 Tage und
Optionsketten nur als aktuellen Stand. Wer sie nicht täglich sichert, verliert sie.

Start:   python collect_market_data.py
Test:    FORCE=true python collect_market_data.py   (ignoriert Uhrzeit-Fenster)
"""
import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ----------------------------------------------------------------------------
# KONFIGURATION - hier Symbole und Umfang anpassen
# ----------------------------------------------------------------------------
FUTURES = ["ES=F", "NQ=F", "YM=F", "RTY=F", "GC=F", "SI=F", "CL=F", "ZN=F"]
ETFS = ["SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "TLT", "XLK", "XLF", "XLE", "USO"]
INDICES = ["^GSPC", "^NDX", "^DJI", "^RUT",
           "^VIX", "^VIX9D", "^VIX3M", "^VXN", "^GVZ", "^VVIX", "^SKEW", "^TNX", "DX-Y.NYB"]
STOCKS = ["AAPL", "MSFT", "NVDA", "AMD", "AMZN", "GOOGL", "META", "TSLA", "AVGO"]

CONFIG = {
    "data_dir": "data",
    "symbols": FUTURES + ETFS + INDICES + STOCKS,   # 1m- und Tagesdaten
    "option_symbols": ["SPY", "QQQ", "GLD", "IWM", "DIA", "SLV", "TLT"],
    "opt_max_days": 60,          # nur Verfälle in den nächsten X Tagen
    "opt_max_expiries": 12,      # höchstens so viele Verfälle pro Symbol
    "opt_strike_range": 0.15,    # nur Strikes innerhalb +/-15 % vom Kurs
    "tz": "America/New_York",
    "run_hour_local": 16,        # nur starten, wenn es in New York 16:xx Uhr ist (= 22:xx Wien)
    "pause_s": 0.7,              # Pause zwischen Abfragen (Yahoo-Limits)
    "retries": 3,
}
# ----------------------------------------------------------------------------

DATA = Path(CONFIG["data_dir"])


def safe(sym: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]", "_", sym)


def retry(fn, label=""):
    err = None
    for i in range(CONFIG["retries"]):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{label}: {err}")


def load_state() -> dict:
    p = DATA / "state.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"last_ts": {}}


def save_state(state: dict):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "state.json").write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def is_trading_day(run_date: date) -> bool:
    df = yf.Ticker("SPY").history(period="5d", interval="1d")
    if df.empty:
        return False
    return pd.Timestamp(df.index[-1]).date() == run_date


# ----------------------------- Tagesdaten -----------------------------------
def update_daily(sym: str) -> int:
    df = retry(lambda: yf.Ticker(sym).history(period="15d", interval="1d", auto_adjust=False), sym)
    if df is None or df.empty:
        return 0
    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize().strftime("%Y-%m-%d")
    df.index.name = "date"

    path = DATA / "daily" / f"{safe(sym)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, index_col="date")
        df = pd.concat([old, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(path)
    return len(df)


# ----------------------------- 1-Minuten-Daten ------------------------------
def collect_intraday(sym: str, state: dict, run_date: date, now_utc: datetime) -> int:
    df = retry(lambda: yf.Ticker(sym).history(period="5d", interval="1m", prepost=True,
                                              auto_adjust=False), sym)
    if df is None or df.empty:
        return 0
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df = df[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]].copy()
    df.index = idx
    df.index.name = "ts_utc"

    df = df[df.index <= pd.Timestamp(now_utc) - pd.Timedelta(minutes=2)]  # unfertige Kerze weglassen
    last = state["last_ts"].get(sym)
    if last:
        df = df[df.index > pd.Timestamp(last)]
    if df.empty:
        return 0

    path = DATA / "prices_1m" / safe(sym) / f"{run_date.isoformat()}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # Wiederholung am selben Tag: zusammenführen
        old = pd.read_csv(path, index_col="ts_utc", parse_dates=True)
        df = pd.concat([old, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(path, compression="gzip")
    state["last_ts"][sym] = df.index.max().isoformat()
    return len(df)


# ----------------------------- Optionsketten --------------------------------
def snapshot_options(sym: str, run_date: date, now_utc: datetime) -> int:
    tk = yf.Ticker(sym)
    hist = retry(lambda: tk.history(period="5d", interval="1d"), sym)
    spot = float(hist["Close"].iloc[-1])

    expiries = retry(lambda: list(tk.options), sym)
    expiries = [e for e in expiries if 0 <= (date.fromisoformat(e) - run_date).days <= CONFIG["opt_max_days"]]
    expiries = expiries[: CONFIG["opt_max_expiries"]]
    if not expiries:
        return 0

    frames = []
    for e in expiries:
        ch = retry(lambda e=e: tk.option_chain(e), f"{sym} {e}")
        for kind, part in (("call", ch.calls), ("put", ch.puts)):
            part = part.copy()
            part["type"] = kind
            part["expiry"] = e
            frames.append(part)
        time.sleep(CONFIG["pause_s"])

    out = pd.concat(frames, ignore_index=True)
    rng = CONFIG["opt_strike_range"]
    out = out[(out["strike"] / spot - 1).abs() <= rng].copy()
    out["underlying_price"] = round(spot, 4)
    out["snapshot_utc"] = now_utc.replace(microsecond=0).isoformat()
    for c in ["lastTradeDate"]:
        if c in out.columns:
            out[c] = out[c].astype(str)

    path = DATA / "options" / safe(sym) / f"{run_date.isoformat()}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, compression="gzip")
    return len(out)


# ----------------------------- Ablauf ---------------------------------------
def notify(text: str):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        try:
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": text}, timeout=20)
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    tz = ZoneInfo(CONFIG["tz"])
    now_local = datetime.now(tz)
    now_utc = datetime.now(timezone.utc)
    force = os.getenv("FORCE", "").lower() in ("1", "true", "yes")

    if not force and now_local.hour != CONFIG["run_hour_local"]:
        print(f"Übersprungen: New York {now_local:%H:%M}, gewünscht {CONFIG['run_hour_local']}:xx.")
        return 0
    run_date = now_local.date()
    if not force and not is_trading_day(run_date):
        print(f"Übersprungen: {run_date} war kein US-Handelstag.")
        return 0

    state = load_state()
    log = {"run_date": run_date.isoformat(), "started_utc": now_utc.isoformat(timespec="seconds"),
           "daily": {}, "intraday_1m": {}, "options": {}, "errors": []}

    for sym in CONFIG["symbols"]:
        for kind, fn in (("daily", lambda s=sym: update_daily(s)),
                         ("intraday_1m", lambda s=sym: collect_intraday(s, state, run_date, now_utc))):
            try:
                log[kind][sym] = fn()
            except Exception as exc:  # noqa: BLE001
                log["errors"].append(f"{kind} {sym}: {exc}")
        time.sleep(CONFIG["pause_s"])

    for sym in CONFIG["option_symbols"]:
        try:
            log["options"][sym] = snapshot_options(sym, run_date, now_utc)
        except Exception as exc:  # noqa: BLE001
            log["errors"].append(f"options {sym}: {exc}")
        time.sleep(CONFIG["pause_s"])

    save_state(state)
    log["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (DATA / "_logs").mkdir(parents=True, exist_ok=True)
    (DATA / "_logs" / f"{run_date.isoformat()}.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    n1m = sum(log["intraday_1m"].values())
    nopt = sum(log["options"].values())
    summary = (f"Market Data {run_date}: {len(log['daily'])} Tagesdaten, {n1m} 1m-Kerzen, "
               f"{nopt} Options-Zeilen, {len(log['errors'])} Fehler")
    print(summary)
    for e in log["errors"][:20]:
        print("  FEHLER", e)
    notify(summary)

    saved_anything = bool(log["daily"]) or n1m > 0 or nopt > 0
    return 0 if saved_anything else 1


if __name__ == "__main__":
    sys.exit(main())
