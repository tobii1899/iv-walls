#!/usr/bin/env python3
"""
IV Walls - automatische Berechnung (Näherung)

Läuft abends nach US-Handelsschluss (16:30 New York = 22:30 Wiener Zeit), holt die Optionskette von SPY/QQQ/GLD,
berechnet den vom Markt eingepreisten Move für den nächsten Handelstag und
leitet daraus Wall-Level ab. Danach Umrechnung auf ES/NQ/GC.

Ausgabe:
  levels/latest.json   aktuelle Level
  levels/history.csv   Verlauf (für Kalibrierung gegen die echten Walls)
  optional Telegram-Nachricht (TELEGRAM_TOKEN, TELEGRAM_CHAT_ID)

HINWEIS: Die exakte Atrain-/Fractal-Formel ist nicht öffentlich. Das hier ist
eine Näherung auf Basis des ATM-Straddles bzw. der ATM-IV. Multiplikatoren
in CONFIG so kalibrieren, dass sie zu den echten Walls passen.
"""
import csv
import json
import math
import os
import sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

CONFIG = {
    "pairs": [
        {"name": "ES", "etf": "SPY", "future": "ES=F", "tick": 0.25},
        {"name": "NQ", "etf": "QQQ", "future": "NQ=F", "tick": 0.25},
        {"name": "GC", "etf": "GLD", "future": "GC=F", "tick": 0.10},
    ],
    # Abstand der Walls in Vielfachen des erwarteten Tages-Moves
    "multipliers": [1.0, 2.0],
    # "straddle": ATM-Straddle-Preis (Markt-Erwartung), "iv": ATM-IV -> Sigma
    "method": "straddle",
    "out_dir": "levels",
    "tz": "America/New_York",
    "run_hour_local": 16,  # nur um 16:xx New-York-Zeit rechnen = 22:xx Wien (außer FORCE=true)
}


def next_trading_day(today: date) -> date:
    d = today + timedelta(days=1)
    while d.weekday() >= 5:  # Sa/So überspringen (US-Feiertage nicht berücksichtigt)
        d += timedelta(days=1)
    return d


def is_trading_day(d: date) -> bool:
    df = yf.Ticker("SPY").history(period="5d", interval="1d")
    return (not df.empty) and pd.Timestamp(df.index[-1]).date() == d


def mid_price(row) -> float:
    bid, ask, last = row.get("bid", 0) or 0, row.get("ask", 0) or 0, row.get("lastPrice", 0) or 0
    if bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return float(last)


def last_price(symbol: str) -> float:
    tk = yf.Ticker(symbol)
    try:
        p = tk.fast_info["last_price"]
        if p and p > 0:
            return float(p)
    except Exception:
        pass
    hist = tk.history(period="5d")
    return float(hist["Close"].iloc[-1])


def atm_move(etf: str, target: date):
    """Liefert (spot, expiry, straddle, iv, n_days) für den ETF."""
    tk = yf.Ticker(etf)
    hist = tk.history(period="5d")
    spot = float(hist["Close"].iloc[-1])

    expiries = [datetime.strptime(e, "%Y-%m-%d").date() for e in tk.options]
    candidates = [e for e in expiries if e >= target]
    if not candidates:
        raise RuntimeError(f"{etf}: kein Verfall ab {target} gefunden")
    expiry = candidates[0]

    chain = tk.option_chain(expiry.strftime("%Y-%m-%d"))
    calls, puts = chain.calls.set_index("strike"), chain.puts.set_index("strike")
    strikes = sorted(set(calls.index) & set(puts.index))
    if not strikes:
        raise RuntimeError(f"{etf}: keine gemeinsamen Strikes")
    k = min(strikes, key=lambda s: abs(s - spot))

    straddle = mid_price(calls.loc[k]) + mid_price(puts.loc[k])
    iv_vals = [calls.loc[k].get("impliedVolatility", 0), puts.loc[k].get("impliedVolatility", 0)]
    iv_vals = [v for v in iv_vals if v and v > 0.01]
    iv = float(np.mean(iv_vals)) if iv_vals else 0.0

    n_days = int(np.busday_count(target, expiry)) + 1  # Handelstage bis Verfall
    return spot, expiry, float(straddle), iv, max(n_days, 1)


def expected_move_1d(spot, straddle, iv, n_days, method):
    if method == "straddle" and straddle > 0:
        return straddle / math.sqrt(n_days), "straddle"
    if iv > 0:
        return spot * iv / math.sqrt(252.0), "iv"
    raise RuntimeError("weder Straddle noch IV brauchbar (Daten nach Börsenschluss oft lückenhaft)")


def round_tick(x, tick):
    return round(round(x / tick) * tick, 4)


def compute(target: date):
    result = {"generated_at": datetime.now(ZoneInfo(CONFIG["tz"])).isoformat(timespec="seconds"),
              "valid_for": target.isoformat(), "method": CONFIG["method"],
              "multipliers": CONFIG["multipliers"], "instruments": {}}
    for p in CONFIG["pairs"]:
        try:
            spot, expiry, straddle, iv, n = atm_move(p["etf"], target)
            em, used = expected_move_1d(spot, straddle, iv, n, CONFIG["method"])
            fut = last_price(p["future"])
            ratio = fut / spot
            etf_levels, fut_levels = {}, {}
            for i, m in enumerate(CONFIG["multipliers"], start=1):
                etf_levels[f"upper{i}"] = round(spot + m * em, 2)
                etf_levels[f"lower{i}"] = round(spot - m * em, 2)
                fut_levels[f"upper{i}"] = round_tick((spot + m * em) * ratio, p["tick"])
                fut_levels[f"lower{i}"] = round_tick((spot - m * em) * ratio, p["tick"])
            result["instruments"][p["name"]] = {
                "etf": p["etf"], "etf_close": round(spot, 2), "expiry_used": expiry.isoformat(),
                "straddle": round(straddle, 3), "atm_iv": round(iv, 4), "expected_move_1d_etf": round(em, 3),
                "calc": used, "future": p["future"], "future_price": round(fut, 2),
                "ratio_future_to_etf": round(ratio, 4),
                "etf_levels": etf_levels, "future_levels": fut_levels,
            }
        except Exception as exc:  # ein Instrument darf die anderen nicht blockieren
            result["instruments"][p["name"]] = {"error": str(exc)}
    return result


def save(result):
    out = CONFIG["out_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "latest.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    hist = os.path.join(out, "history.csv")
    new = not os.path.exists(hist)
    with open(hist, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["valid_for", "instrument", "etf_close", "expected_move_1d_etf", "calc",
                        "upper2", "upper1", "lower1", "lower2", "future_price"])
        for name, d in result["instruments"].items():
            if "error" in d:
                continue
            fl = d["future_levels"]
            w.writerow([result["valid_for"], name, d["etf_close"], d["expected_move_1d_etf"], d["calc"],
                        fl.get("upper2"), fl.get("upper1"), fl.get("lower1"), fl.get("lower2"), d["future_price"]])


def format_message(result) -> str:
    lines = [f"IV Walls für {result['valid_for']} (Methode: {result['method']})"]
    for name, d in result["instruments"].items():
        if "error" in d:
            lines.append(f"\n{name}: FEHLER - {d['error']}")
            continue
        fl = d["future_levels"]
        lines.append(
            f"\n{name} (aus {d['etf']}, Verfall {d['expiry_used']})\n"
            f"  Upper 2: {fl.get('upper2')}\n  Upper 1: {fl.get('upper1')}\n"
            f"  Lower 1: {fl.get('lower1')}\n  Lower 2: {fl.get('lower2')}"
        )
    lines.append("\nTradingView: Modus 'Manuell', 'Umrechnen' AUS, Werte direkt eintragen.")
    return "\n".join(lines)


def notify(text: str):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat, "text": text}, timeout=20)


def main():
    now = datetime.now(ZoneInfo(CONFIG["tz"]))
    force = os.getenv("FORCE", "").lower() in ("1", "true", "yes")
    if not force and now.hour != CONFIG["run_hour_local"]:
        print(f"Übersprungen: lokal {now:%H:%M}, gewünscht {CONFIG['run_hour_local']}:xx Uhr.")
        return 0
    if not force and not is_trading_day(now.date()):
        print(f"Übersprungen: {now.date()} war kein US-Handelstag.")
        return 0

    target = next_trading_day(now.date())
    result = compute(target)
    save(result)
    msg = format_message(result)
    print(msg)
    notify(msg)
    failed = all("error" in d for d in result["instruments"].values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
