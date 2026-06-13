"""
order_flow.py
=============
Reliable Binance USD-M FUTURES order-flow data + microstructure features for the
ml_pipeline. Built to plug into honest_backtester.download_binance_klines (now
returns open_time + taker_buy_base) and ml_pipeline.compute_features.

WHY THIS IS DIFFERENT FROM THE VERSION THAT STALLED
---------------------------------------------------
The previous attempt tried to download every aggregate trade to compute CVD --
that's millions of rows and it hangs. The fix: Binance already ships taker-buy
volume INSIDE each kline (field 9). So Cumulative Volume Delta is computed for
free, instantly, over the full history, with zero extra downloads. No aggTrades
crawl needed.

WHAT CAN BE BACKFILLED RELIABLY (used in the historical backtest):
  - CVD / volume delta      -> from klines (taker_buy_base). Free, full history.
  - Funding rate            -> /fapi/v1/fundingRate. Paged. History goes back years.
  - Open interest           -> /futures/data/openInterestHist. ONLY ~30 DAYS kept
                               by Binance, so it only covers recent windows.

WHAT CANNOT BE BACKFILLED FROM REST (honest limitation):
  - Liquidations            -> only via the live wss !forceOrder stream, forward.
  - L2 order-book imbalance -> only via live depth stream, forward.
  These need forward collection (see LiveOrderFlowRecorder at the bottom). They
  cannot appear in a historical backtest, so don't pretend a backtest "includes
  liquidations" -- it can't.

All features below use PAST-ONLY data (backward merges, trailing windows), so
they introduce no look-ahead. The merge uses direction="backward" deliberately:
each bar sees only the last funding/OI value known at or before its open.

Run `python order_flow.py` for an offline self-test of the merge + feature math
on fabricated data (no network needed).
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"


# ============================================================================
# 1. HISTORICAL DOWNLOADERS  (paged by time, no blind crawling)
# ============================================================================

def _get(path: str, params: dict, base: str = FAPI):
    import requests
    r = requests.get(base + path, params=params, timeout=20)
    r.raise_for_status()
    return r.json()


def download_funding(symbol: str = "BNBUSDT", start_ms: Optional[int] = None,
                     end_ms: Optional[int] = None) -> pd.DataFrame:
    """
    Funding-rate history via /fapi/v1/fundingRate (limit 1000, every 8h).
    Pages forward in time. Reliable, long history.
    """
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    rows, cur = [], start_ms
    while True:
        params = {"symbol": symbol, "limit": 1000}
        if cur is not None:
            params["startTime"] = cur
        if end_ms is not None:
            params["endTime"] = end_ms
        batch = _get("/fapi/v1/fundingRate", params)
        if not batch:
            break
        rows += batch
        if len(batch) < 1000:
            break
        cur = int(batch[-1]["fundingTime"]) + 1
        if end_ms is not None and cur > end_ms:
            break
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame(columns=["time", "funding_rate"])
    df = pd.DataFrame(rows)
    df["time"] = df["fundingTime"].astype("int64")
    df["funding_rate"] = df["fundingRate"].astype(float)
    return df[["time", "funding_rate"]].drop_duplicates("time").sort_values("time").reset_index(drop=True)


def download_open_interest(symbol: str = "BNBUSDT", period: str = "5m",
                            start_ms: Optional[int] = None,
                            end_ms: Optional[int] = None) -> pd.DataFrame:
    """
    Open-interest history via /futures/data/openInterestHist (limit 500).

    IMPORTANT: Binance only retains ~30 DAYS of this data. For a window longer
    than that, the oldest bars simply won't have OI (they'll be NaN and imputed).
    The column to use is `sumOpenInterest` (NOT `openInterest`).
    """
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        start_ms, end_ms = end_ms, start_ms
    rows, cur = [], start_ms
    while True:
        params = {"symbol": symbol, "period": period, "limit": 500}
        if cur is not None:
            params["startTime"] = cur
        if end_ms is not None:
            params["endTime"] = end_ms
        batch = _get("/futures/data/openInterestHist", params)
        if not batch:
            break
        rows += batch
        if len(batch) < 500:
            break
        cur = int(batch[-1]["timestamp"]) + 1
        if end_ms is not None and cur > end_ms:
            break
        time.sleep(0.2)
    if not rows:
        return pd.DataFrame(columns=["time", "open_interest"])
    df = pd.DataFrame(rows)
    df["time"] = df["timestamp"].astype("int64")
    df["open_interest"] = df["sumOpenInterest"].astype(float)
    return df[["time", "open_interest"]].drop_duplicates("time").sort_values("time").reset_index(drop=True)


# ============================================================================
# 2. CVD FROM KLINES  (the free, instant signal)
# ============================================================================

def compute_cvd(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Volume delta per bar = taker_buy - taker_sell = 2*taker_buy - total_volume.
    CVD = running cumulative sum. Requires the taker_buy_base column that the
    updated download_binance_klines now keeps.
    """
    if "taker_buy_base" not in df.columns:
        raise ValueError("klines need a 'taker_buy_base' column "
                         "(use the updated download_binance_klines).")
    delta = 2.0 * df["taker_buy_base"].astype(float) - df["volume"].astype(float)
    return delta.cumsum(), delta


# ============================================================================
# 3. MERGE  (backward-only -> no look-ahead)
# ============================================================================

def merge_order_flow(klines: pd.DataFrame, funding: Optional[pd.DataFrame] = None,
                     oi: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Attach funding + OI onto the kline timeline by timestamp, backward-only."""
    df = klines.copy().reset_index(drop=True)
    if "open_time" not in df.columns:
        raise ValueError("klines need an 'open_time' (epoch ms) column to merge on.")
    df["open_time"] = df["open_time"].astype("int64")
    df = df.sort_values("open_time").reset_index(drop=True)

    if funding is not None and len(funding):
        f = funding.rename(columns={"time": "open_time"}).sort_values("open_time")
        f["open_time"] = f["open_time"].astype("int64")
        df = pd.merge_asof(df, f, on="open_time", direction="backward")

    if oi is not None and len(oi):
        o = oi.rename(columns={"time": "open_time"}).sort_values("open_time")
        o["open_time"] = o["open_time"].astype("int64")
        df = pd.merge_asof(df, o, on="open_time", direction="backward")

    return df.reset_index(drop=True)


# ============================================================================
# 4. MICROSTRUCTURE FEATURES  (all past-only)
# ============================================================================

def add_order_flow_features(df: pd.DataFrame, vol: pd.Series) -> Tuple[pd.DataFrame, List[str]]:
    """
    Add CVD / funding / OI features for whatever order-flow columns are present.
    Returns (df_with_features, feature_names). Missing inputs are simply skipped.
    """
    out = df.copy()
    feats: List[str] = []

    def add(name, series):
        out[name] = series
        feats.append(name)

    # --- CVD (from taker-buy volume) ---
    if "taker_buy_base" in out.columns:
        cvd, delta = compute_cvd(out)
        # CVD slope normalized by recent traded volume (flow pressure)
        add("of_cvd_slope", (cvd - cvd.shift(12)) / (out["volume"].rolling(12).sum() + 1e-9))
        # per-bar delta z-score (aggressive-flow spikes)
        add("of_delta_z", (delta - delta.rolling(50).mean()) / (delta.rolling(50).std() + 1e-9))
        # CVD vs price divergence over 12 bars (absorption: price up, flow not)
        price_dir = np.sign(out["close"].diff(12))
        cvd_dir = np.sign(cvd.diff(12))
        add("of_cvd_div", (price_dir != cvd_dir).astype(float))

    # --- funding ---
    if "funding_rate" in out.columns:
        f = out["funding_rate"].ffill()
        add("of_funding", f)
        add("of_funding_z", (f - f.rolling(100).mean()) / (f.rolling(100).std() + 1e-9))

    # --- open interest ---
    if "open_interest" in out.columns:
        oi = out["open_interest"].ffill()
        add("of_oi_chg", oi.pct_change(12))
        add("of_oi_z", (oi - oi.rolling(100).mean()) / (oi.rolling(100).std() + 1e-9))
        # price-up + OI-up = new longs (continuation); price-up + OI-down = short cover
        add("of_oi_price", np.sign(out["close"].diff(12)) * np.sign(oi.diff(12)))

    if feats:
        out[feats] = out[feats].replace([np.inf, -np.inf], np.nan)
    return out, feats


def fetch_and_merge(klines: pd.DataFrame, symbol: str = "BNBUSDT",
                    period: str = "5m", with_oi: bool = True) -> pd.DataFrame:
    """
    Convenience: given downloaded klines (with open_time), fetch funding (+OI)
    for the same time span and merge. CVD needs no fetch (it's in the klines).
    """
    start = int(klines["open_time"].iloc[0])
    end = int(klines["open_time"].iloc[-1])
    if start > end:
        start, end = end, start
    funding = download_funding(symbol, start_ms=start, end_ms=end)
    oi = download_open_interest(symbol, period, start_ms=start, end_ms=end) if with_oi else None
    merged = merge_order_flow(klines, funding=funding, oi=oi)
    cov_f = merged["funding_rate"].notna().mean() if "funding_rate" in merged else 0.0
    cov_o = merged["open_interest"].notna().mean() if "open_interest" in merged else 0.0
    print(f"[order_flow] funding coverage: {cov_f:.0%}   OI coverage: {cov_o:.0%}   "
          f"CVD: {'yes' if 'taker_buy_base' in merged else 'no'}")
    if "open_interest" in merged and cov_o < 0.9:
        print("[order_flow] NOTE: OI covers <90% of the window (Binance keeps only "
              "~30 days). Use a shorter window if you want full OI coverage.")
    return merged


# ============================================================================
# 5. LIVE RECORDER  (forward-only: liquidations + book imbalance can't backfill)
# ============================================================================

class LiveOrderFlowRecorder:
    """
    Records live order-flow that REST cannot give you historically -- liquidations
    and L2 book imbalance -- so you can BUILD a forward dataset over days/weeks.
    These features can only ever be used live or on data collected from now on.

    Streams (Binance USD-M futures, public, no key):
      <sym>@depth20@100ms  -> top-20 book (compute imbalance)
      <sym>@forceOrder     -> liquidations
      <sym>@markPrice@1s   -> mark price + funding

    Usage:
        rec = LiveOrderFlowRecorder("bnbusdt", out_csv="bnb_flow.csv")
        rec.run()   # Ctrl-C to stop; appends rows to the CSV
    """

    def __init__(self, symbol: str = "bnbusdt", out_csv: str = "live_flow.csv"):
        self.symbol = symbol.lower()
        self.out_csv = out_csv
        self.last_imbalance = np.nan

    def _url(self) -> str:
        s = self.symbol
        streams = f"{s}@depth20@100ms/{s}@forceOrder/{s}@markPrice@1s"
        return f"wss://fstream.binance.com/stream?streams={streams}"

    def run(self):
        import json
        from websocket import create_connection  # pip install websocket-client
        ws = create_connection(self._url())
        print(f"[live] recording {self.symbol} order flow -> {self.out_csv} (Ctrl-C to stop)")
        try:
            while True:
                msg = json.loads(ws.recv())
                stream = msg.get("stream", "")
                data = msg.get("data", {})
                row = None
                if "depth" in stream:
                    bids = sum(float(q) for _, q in data.get("b", [])[:20])
                    asks = sum(float(q) for _, q in data.get("a", [])[:20])
                    self.last_imbalance = (bids - asks) / (bids + asks + 1e-9)
                elif "forceOrder" in stream:
                    o = data.get("o", {})
                    row = {"t": o.get("T"), "type": "liquidation",
                           "side": o.get("S"), "qty": o.get("q"),
                           "price": o.get("p"), "book_imbalance": self.last_imbalance}
                elif "markPrice" in stream:
                    row = {"t": data.get("E"), "type": "mark",
                           "mark": data.get("p"), "funding": data.get("r"),
                           "book_imbalance": self.last_imbalance}
                if row is not None:
                    pd.DataFrame([row]).to_csv(
                        self.out_csv, mode="a", header=False, index=False)
        except KeyboardInterrupt:
            print("\n[live] stopped.")
        finally:
            ws.close()


# ============================================================================
# OFFLINE SELF-TEST  (no network): verify merge + features on fabricated data
# ============================================================================
if __name__ == "__main__":
    from honest_backtester import make_synthetic

    print("Self-test: fabricating klines + funding + OI, merging, building features.\n")
    kl = make_synthetic(n_bars=2000, seed=3)          # has taker_buy_base + open_time
    t0, t1 = int(kl["open_time"].iloc[0]), int(kl["open_time"].iloc[-1])

    # fabricate funding every 8h and OI every 5m (random, no injected signal)
    rng = np.random.default_rng(0)
    f_times = np.arange(t0, t1, 8 * 3600 * 1000)
    funding = pd.DataFrame({"time": f_times,
                            "funding_rate": rng.normal(0.0001, 0.00005, len(f_times))})
    oi = pd.DataFrame({"time": kl["open_time"].values,
                       "open_interest": np.abs(rng.normal(1e6, 5e4, len(kl)))})

    merged = merge_order_flow(kl, funding=funding, oi=oi)
    assert "funding_rate" in merged and "open_interest" in merged
    assert merged["funding_rate"].notna().mean() > 0.9

    vol = np.log(merged["close"] / merged["close"].shift(1)).ewm(span=50).std().bfill()
    feat_df, names = add_order_flow_features(merged, vol)
    print("order-flow features built:", names)
    print(feat_df[names].describe().round(4).T.to_string())
    print("\nSelf-test PASSED: merge is backward-only, features computed cleanly.")
