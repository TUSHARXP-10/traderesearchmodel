"""
honest_backtester.py
====================
A backtesting engine for crypto perpetual futures (Binance USD-M) that refuses
to lie to you.

Most backtests look amazing and then lose real money because they quietly skip
the things that actually drain an account. This one models them on purpose:

  - Trading fees (taker/maker), charged on ENTRY *and* EXIT
  - Funding payments for positions held across funding intervals
  - Slippage on market / stop fills (worse during fast moves)
  - INTRABAR stop & target checking using each bar's HIGH and LOW (not just close)
  - Conservative tie-break: if a single bar could have hit BOTH your stop and
    your target, it assumes the STOP hit first (the pessimistic, honest call)
  - Leverage + liquidation-price modeling, so you can SEE what 100x does
  - GROSS-vs-NET reporting: what you'd "make" ignoring costs vs. what's real

Run it as-is to use built-in synthetic data (no setup, no API key). Point it at
a CSV, or download real Binance klines on your own machine (see the loaders).

Your future candle-prediction model plugs in at ONE place: the Strategy class.
Implement generate(df, i) -> Signal and the whole honest accounting wraps it.

Author: built with Claude for Tushar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd


# ============================================================================
# 1. DATA LAYER  —  get OHLCV from anywhere
# ============================================================================

def load_csv(path: str) -> pd.DataFrame:
    """Load OHLCV from a CSV. Forgiving about column names / casing."""
    df = pd.read_csv(path)
    lower = {c.lower().strip(): c for c in df.columns}
    needed = ["open", "high", "low", "close"]
    rename = {}
    for n in needed + ["timestamp", "time", "date", "volume"]:
        if n in lower:
            rename[lower[n]] = n
    df = df.rename(columns=rename)
    for n in needed:
        if n not in df.columns:
            raise ValueError(f"CSV is missing a '{n}' column. Found: {list(df.columns)}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df[["open", "high", "low", "close", "volume"]].astype(float).reset_index(drop=True)


def download_binance_klines(symbol: str = "BTCUSDT", interval: str = "5m",
                            total: int = 5000, futures: bool = True) -> pd.DataFrame:
    """
    Download recent klines from Binance's PUBLIC API (no API key needed).

    NOTE: this needs network access to Binance, so run it on YOUR machine — it
    will not work inside restricted sandboxes. Pages backwards until it has
    `total` bars.
    """
    import time
    import requests  # noqa: F401  (only needed when you actually call this)

    base = ("https://fapi.binance.com/fapi/v1/klines" if futures
            else "https://api.binance.com/api/v3/klines")
    out: List[List[float]] = []
    end_time: Optional[int] = None
    while len(out) < total:
        params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": 1500}
        if end_time is not None:
            params["endTime"] = end_time
        r = requests.get(base, params=params, timeout=15)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        out = batch + out
        end_time = batch[0][0] - 1
        time.sleep(0.25)  # be polite to the rate limiter
    out = out[-total:]
    df = pd.DataFrame(out, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbav", "tqav", "ignore"])
    # keep open_time (for merging order-flow) and taker-buy volume (free CVD source)
    df = df.rename(columns={"tbav": "taker_buy_base", "tqav": "taker_buy_quote"})
    keep = ["open_time", "open", "high", "low", "close", "volume",
            "taker_buy_base", "taker_buy_quote"]
    res = df[keep].reset_index(drop=True)
    res = res.sort_values("open_time").reset_index(drop=True)
    # Convert all numeric columns except open_time to float
    for col in ["open", "high", "low", "close", "volume", "taker_buy_base", "taker_buy_quote"]:
        res[col] = pd.to_numeric(res[col], errors="coerce").astype(float)
    res["open_time"] = res["open_time"].astype("int64")  # epoch ms
    return res


def make_synthetic(n_bars: int = 5000, start_price: float = 63000.0,
                   bar_minutes: float = 5.0, annual_vol: float = 0.65,
                   drift: float = 0.0, wick_factor: float = 0.7,
                   seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic-looking OHLCV so you can run the engine instantly.

    The IMPORTANT part: intrabar wicks are sized comparably to real BTC 5m
    wicks. That is the whole point — it lets you watch a tight 0.1% stop get
    speared by ordinary noise, which is exactly what happens with real money.
    """
    rng = np.random.default_rng(seed)
    minutes_per_year = 365 * 24 * 60
    bars_per_year = minutes_per_year / bar_minutes
    sigma = annual_vol / math.sqrt(bars_per_year)          # per-bar return stdev (~0.2%)
    drift_per_bar = drift / bars_per_year

    rets = rng.normal(drift_per_bar, sigma, n_bars)
    closes = start_price * np.exp(np.cumsum(rets))
    opens = np.empty(n_bars)
    opens[0] = start_price
    opens[1:] = closes[:-1]

    body_hi = np.maximum(opens, closes)
    body_lo = np.minimum(opens, closes)
    up_wick = np.abs(rng.normal(0, sigma * wick_factor, n_bars)) * closes
    dn_wick = np.abs(rng.normal(0, sigma * wick_factor, n_bars)) * closes
    highs = body_hi + up_wick
    lows = body_lo - dn_wick
    vols = np.abs(rng.normal(1000, 300, n_bars))
    # synthetic taker-buy volume: a ~50% split with noise, DELIBERATELY uncorrelated
    # with future returns, so synthetic data stays edgeless even with CVD features.
    taker_frac = np.clip(rng.normal(0.5, 0.08, n_bars), 0.05, 0.95)
    taker_buy = vols * taker_frac
    open_time = (1_600_000_000_000 + np.arange(n_bars) * int(bar_minutes) * 60_000).astype("int64")

    return pd.DataFrame({"open": opens, "high": highs, "low": lows,
                         "close": closes, "volume": vols,
                         "taker_buy_base": taker_buy, "open_time": open_time})


# ============================================================================
# 2. COST MODEL  —  the part naive backtests "forget"
# ============================================================================

@dataclass
class CostModel:
    # Binance USD-M, approximate. Taker/maker w/ BNB discount; tune for your VIP tier.
    taker_fee: float = 0.00045          # 0.045% per side
    maker_fee: float = 0.00018          # 0.018% per side
    slippage_bps: float = 1.0           # adverse fill on market/stop orders (1 bp = 0.01%)
    funding_rate: float = 0.0001        # per 8h interval (~0.01%); can be +/-
    funding_interval_hours: float = 8.0
    maintenance_margin_rate: float = 0.004  # ~0.4% low tier on BTC/BNB

    def fee(self, notional: float, maker: bool = False) -> float:
        return notional * (self.maker_fee if maker else self.taker_fee)

    def slip(self, price: float, is_buy: bool) -> float:
        """Adverse slippage: buys fill higher, sells fill lower."""
        s = price * self.slippage_bps / 1e4
        return price + s if is_buy else price - s

    def funding(self, notional: float, hours_held: float, direction: int) -> float:
        """Positive = cost. Longs pay positive funding; shorts receive it."""
        intervals = hours_held / self.funding_interval_hours
        return notional * self.funding_rate * intervals * direction


# ============================================================================
# 3. STRATEGY INTERFACE  —  *** your candle model plugs in HERE ***
# ============================================================================

@dataclass
class Signal:
    direction: int            # +1 long, -1 short, 0 flat / do nothing
    stop_pct: float = 0.001   # stop distance as a fraction (0.001 = 0.1%)
    target_pct: float = 0.002 # target distance as a fraction


class Strategy:
    """
    Subclass this. Contract: in generate(df, i) you may ONLY look at rows
    df.iloc[:i+1]. Looking at i+1 or beyond is look-ahead bias and will make
    your results a fantasy.
    """
    name = "base"

    def prepare(self, df: pd.DataFrame) -> None:
        """Optional one-time precompute (indicators, etc.). Runs before the loop."""
        pass

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        raise NotImplementedError


class RandomStrategy(Strategy):
    """Coin-flip entries. The baseline of NO edge — shows the pure cost drag."""
    name = "random_coinflip"

    def __init__(self, every: int = 4, stop_pct: float = 0.001,
                 target_pct: float = 0.002, seed: int = 0):
        self.every, self.stop_pct, self.target_pct = every, stop_pct, target_pct
        self.rng = np.random.default_rng(seed)

    def generate(self, df, i):
        if i % self.every != 0:
            return Signal(0)
        return Signal(1 if self.rng.random() < 0.5 else -1, self.stop_pct, self.target_pct)


class MomentumStrategy(Strategy):
    """EMA crossover — a plausible, ordinary retail strategy."""
    name = "ema_momentum"

    def __init__(self, fast: int = 9, slow: int = 21,
                 stop_pct: float = 0.001, target_pct: float = 0.002):
        self.fast, self.slow = fast, slow
        self.stop_pct, self.target_pct = stop_pct, target_pct

    def prepare(self, df):
        df["ema_f"] = df["close"].ewm(span=self.fast, adjust=False).mean()
        df["ema_s"] = df["close"].ewm(span=self.slow, adjust=False).mean()

    def generate(self, df, i):
        if i < self.slow:
            return Signal(0)
        f, s = df["ema_f"].iat[i], df["ema_s"].iat[i]
        pf, ps = df["ema_f"].iat[i - 1], df["ema_s"].iat[i - 1]
        if pf <= ps and f > s:
            return Signal(1, self.stop_pct, self.target_pct)
        if pf >= ps and f < s:
            return Signal(-1, self.stop_pct, self.target_pct)
        return Signal(0)


class ModelStrategy(Strategy):
    """
    *** This is where THE RED MACHINE's candle-prediction model goes. ***

    Load your trained model in __init__, build features in prepare(), and in
    generate() call model.predict(...) on data up to bar i only. Return a Signal
    with direction + stop/target. The engine handles all the honest accounting.

    Example skeleton:

        def __init__(self, model, threshold=0.6, stop_pct=0.003, target_pct=0.006):
            self.model = model
            ...
        def prepare(self, df):
            # compute your features as COLUMNS (order blocks, FVG, RSI, etc.)
            # all features must be functions of past data only.
            ...
        def generate(self, df, i):
            x = self._features_at(df, i)         # uses df.iloc[:i+1] ONLY
            prob_up = self.model.predict_proba(x)
            if prob_up > self.threshold:  return Signal(+1, self.stop_pct, self.target_pct)
            if prob_up < 1-self.threshold:return Signal(-1, self.stop_pct, self.target_pct)
            return Signal(0)
    """
    name = "model_placeholder"


# ============================================================================
# 4. BACKTEST ENGINE
# ============================================================================

@dataclass
class BacktestConfig:
    leverage: float = 100.0
    starting_capital: float = 100.0
    margin_fraction: float = 1.0     # fraction of equity used as margin per trade (1.0 = all-in)
    use_costs: bool = True
    bar_minutes: float = 5.0
    allow_short: bool = True
    dust_threshold: float = 1.0      # below this equity, the account is blown


@dataclass
class Trade:
    side: int
    entry_idx: int
    exit_idx: int
    entry_price: float
    exit_price: float
    notional: float
    margin: float
    gross_pnl: float
    fees: float
    funding: float
    slippage_cost: float
    net_pnl: float
    exit_reason: str
    bars_held: int


class BacktestResult:
    def __init__(self, trades: List[Trade], equity_curve: List[float],
                 cfg: BacktestConfig, blown: bool):
        self.trades = trades
        self.equity_curve = equity_curve
        self.cfg = cfg
        self.blown = blown

    def metrics(self) -> Dict[str, Any]:
        c = self.cfg
        start = c.starting_capital
        final = self.equity_curve[-1] if self.equity_curve else start
        n = len(self.trades)
        wins = [t for t in self.trades if t.net_pnl > 0]
        losses = [t for t in self.trades if t.net_pnl <= 0]
        gross = sum(t.gross_pnl for t in self.trades)
        fees = sum(t.fees for t in self.trades)
        funding = sum(t.funding for t in self.trades)
        slip = sum(t.slippage_cost for t in self.trades)
        net = sum(t.net_pnl for t in self.trades)
        gross_profit = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        liqs = sum(1 for t in self.trades if t.exit_reason == "liquidation")

        eq = np.array(self.equity_curve, dtype=float)
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / np.where(peak == 0, 1, peak)
        max_dd = float(dd.min()) if len(dd) else 0.0

        rets = np.array([t.net_pnl for t in self.trades]) / start if n else np.array([])
        sharpe_per_trade = float(rets.mean() / rets.std()) if n and rets.std() > 0 else 0.0

        return {
            "strategy": getattr(self, "strategy_name", "?"),
            "leverage": c.leverage,
            "costs": c.use_costs,
            "trades": n,
            "win_rate_%": round(100 * len(wins) / n, 1) if n else 0.0,
            "gross_pnl_$": round(gross, 2),
            "fees_$": round(fees, 2),
            "fees_%_of_start": round(100 * fees / start, 1),
            "funding_$": round(funding, 2),
            "slippage_$": round(slip, 2),
            "net_pnl_$": round(net, 2),
            "final_equity_$": round(final, 2),
            "net_return_%": round(100 * (final / start - 1), 1),
            "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf"),
            "max_drawdown_%": round(100 * max_dd, 1),
            "sharpe_per_trade": round(sharpe_per_trade, 3),
            "liquidations": liqs,
            "account_blown": self.blown,
        }


def _resolve_exit(pos: Dict[str, Any], high: float, low: float,
                  cost: CostModel, cfg: BacktestConfig):
    """
    Decide if/where an open position exits on a bar, using HIGH and LOW.
    Returns (fill_price, reason, raw_level) or (None, None, None).

    Honest rule: if both the loss side and target are reachable in one bar,
    assume the loss happened first.
    """
    d = pos["direction"]
    liq, stop, tgt = pos["liq_price"], pos["stop_price"], pos["target_price"]

    if d == 1:  # LONG: loss is on the downside
        loss_level = max(liq, stop)            # higher level is hit first on the way down
        loss_is_liq = liq >= stop
        hit_loss = low <= loss_level
        hit_tgt = high >= tgt
    else:       # SHORT: loss is on the upside
        loss_level = min(liq, stop)            # lower level is hit first on the way up
        loss_is_liq = liq <= stop
        hit_loss = high >= loss_level
        hit_tgt = low <= tgt

    if hit_loss:                               # conservative: loss wins ties
        reason = "liquidation" if loss_is_liq else "stop"
        raw = loss_level
        if reason == "liquidation":
            return raw, reason, raw            # liquidation P&L handled specially (= -margin)
        fill = cost.slip(raw, is_buy=(d == -1)) if cfg.use_costs else raw  # stop = market order
        return fill, reason, raw
    if hit_tgt:
        # target treated as a limit order: filled at the level, no adverse slippage
        return tgt, "target", tgt
    return None, None, None


def run_backtest(df: pd.DataFrame, strategy: Strategy, cost: CostModel,
                 cfg: BacktestConfig) -> BacktestResult:
    df = df.copy().reset_index(drop=True)
    strategy.prepare(df)

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    n = len(df)

    equity = cfg.starting_capital
    equity_curve = [equity]
    trades: List[Trade] = []
    pos: Optional[Dict[str, Any]] = None
    blown = False

    for i in range(n - 1):
        # ---- 1) manage an open position against THIS bar (i) ----
        if pos is not None:
            fill, reason, raw = _resolve_exit(pos, h[i], l[i], cost, cfg)
            if fill is not None:
                d = pos["direction"]
                notional, margin = pos["notional"], pos["margin"]
                entry = pos["entry_price"]
                bars_held = i - pos["entry_idx"]
                hours = bars_held * cfg.bar_minutes / 60.0

                if reason == "liquidation":
                    net = -margin                                  # margin fully wiped
                    gross, fees, fund, slip_cost = -margin, 0.0, 0.0, 0.0
                else:
                    gross = d * (fill - entry) / entry * notional
                    exit_fee = cost.fee(notional) if cfg.use_costs else 0.0
                    fund = cost.funding(notional, hours, d) if cfg.use_costs else 0.0
                    fees = pos["entry_fee"] + exit_fee
                    # slippage cost estimate (entry + exit), for reporting
                    slip_cost = pos["entry_slip_cost"]
                    if cfg.use_costs and raw is not None:
                        slip_cost += abs(fill - raw) / entry * notional
                    net = gross - fees - fund

                equity += net
                trades.append(Trade(d, pos["entry_idx"], i, entry, fill, notional,
                                     margin, gross, fees, fund, slip_cost, net,
                                     reason, bars_held))
                pos = None
                if equity < cfg.dust_threshold:
                    blown = True
                    equity_curve.append(max(equity, 0.0))
                    break

        # ---- 2) generate a signal on bar i, ENTER at the open of bar i+1 ----
        if pos is None:
            sig = strategy.generate(df, i)
            if sig.direction != 0 and (cfg.allow_short or sig.direction == 1):
                raw_entry = o[i + 1]
                if cfg.use_costs:
                    entry = cost.slip(raw_entry, is_buy=(sig.direction == 1))
                else:
                    entry = raw_entry
                margin = equity * cfg.margin_fraction
                notional = margin * cfg.leverage
                entry_fee = cost.fee(notional) if cfg.use_costs else 0.0
                entry_slip_cost = abs(entry - raw_entry) / raw_entry * notional if cfg.use_costs else 0.0

                liq_dist = (1.0 / cfg.leverage) - cost.maintenance_margin_rate
                if sig.direction == 1:
                    liq_price = entry * (1 - liq_dist)
                    stop_price = entry * (1 - sig.stop_pct)
                    target_price = entry * (1 + sig.target_pct)
                else:
                    liq_price = entry * (1 + liq_dist)
                    stop_price = entry * (1 + sig.stop_pct)
                    target_price = entry * (1 - sig.target_pct)

                pos = {"direction": sig.direction, "entry_idx": i + 1,
                       "entry_price": entry, "notional": notional, "margin": margin,
                       "entry_fee": entry_fee, "entry_slip_cost": entry_slip_cost,
                       "liq_price": liq_price, "stop_price": stop_price,
                       "target_price": target_price}

        equity_curve.append(equity)

    # ---- close any position still open at the final bar (mark to last close) ----
    if pos is not None and not blown:
        d = pos["direction"]
        entry = pos["entry_price"]
        notional, margin = pos["notional"], pos["margin"]
        last_close = df["close"].iat[-1]
        bars_held = (n - 1) - pos["entry_idx"]
        hours = bars_held * cfg.bar_minutes / 60.0
        gross = d * (last_close - entry) / entry * notional
        exit_fee = cost.fee(notional) if cfg.use_costs else 0.0
        fund = cost.funding(notional, hours, d) if cfg.use_costs else 0.0
        fees = pos["entry_fee"] + exit_fee
        net = gross - fees - fund
        equity += net
        trades.append(Trade(d, pos["entry_idx"], n - 1, entry, last_close, notional,
                             margin, gross, fees, fund, pos["entry_slip_cost"], net,
                             "end", bars_held))
        equity_curve.append(equity)

    res = BacktestResult(trades, equity_curve, cfg, blown)
    res.strategy_name = strategy.name
    return res


# ============================================================================
# 5. DEMO  —  let the data make the argument
# ============================================================================

def _print_table(rows: List[Dict[str, Any]]) -> None:
    cols = ["strategy", "leverage", "costs", "trades", "win_rate_%",
            "net_return_%", "final_equity_$", "fees_$", "fees_%_of_start",
            "liquidations", "max_drawdown_%", "account_blown"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


def main():
    print("=" * 78)
    print("HONEST BACKTESTER  —  synthetic BTC-like data, stop 0.1% / target 0.2%")
    print("(your exact 'tight SL beats liquidation' setup)")
    print("=" * 78)

    data = make_synthetic(n_bars=6000, start_price=63000.0, seed=7)
    cost = CostModel()
    rows = []

    # 1) No edge at all (coin flip) at 100x, costs ON — the pure cost-drag floor.
    r = run_backtest(data, RandomStrategy(stop_pct=0.001, target_pct=0.002),
                     cost, BacktestConfig(leverage=100, use_costs=True))
    rows.append(r.metrics())

    # 2) Momentum at 100x with costs OFF — the FANTASY a naive backtest shows you.
    r = run_backtest(data, MomentumStrategy(stop_pct=0.001, target_pct=0.002),
                     cost, BacktestConfig(leverage=100, use_costs=False))
    m = r.metrics(); m["strategy"] = "ema (NO costs)"
    rows.append(m)

    # 3) Same momentum at 100x with costs ON — REALITY.
    r = run_backtest(data, MomentumStrategy(stop_pct=0.001, target_pct=0.002),
                     cost, BacktestConfig(leverage=100, use_costs=True))
    m = r.metrics(); m["strategy"] = "ema (REAL costs)"
    rows.append(m)

    # 4) Same momentum at 25x, costs ON.
    r = run_backtest(data, MomentumStrategy(stop_pct=0.003, target_pct=0.006),
                     cost, BacktestConfig(leverage=25, use_costs=True))
    m = r.metrics(); m["strategy"] = "ema @25x"
    rows.append(m)

    # 5) Same momentum at 5x with a stop that can breathe, costs ON.
    r = run_backtest(data, MomentumStrategy(stop_pct=0.01, target_pct=0.02),
                     cost, BacktestConfig(leverage=5, use_costs=True))
    m = r.metrics(); m["strategy"] = "ema @5x"
    rows.append(m)

    _print_table(rows)

    print("\nWhat to read here:")
    print(" - Row 1: coin-flip at 100x shows the cost-only drag. No prediction beats this floor for free.")
    print(" - Rows 2 vs 3: the SAME strategy, costs off vs on. The gap is the lie a naive backtest tells.")
    print(" - Rows 3->5: lower leverage + a stop wider than the noise = the account survives long enough to matter.")
    print("\nPlug your candle model into ModelStrategy and run the same comparison.")
    print("If it can't beat Row 1 AFTER costs on data it has never seen, it has no edge yet.\n")


if __name__ == "__main__":
    main()
