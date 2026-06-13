"""
ml_pipeline.py
==============
An HONEST machine-learning pipeline for short-term prediction on crypto perp
futures (BNBUSDT / BTCUSDT), built to plug straight into honest_backtester.py.

It implements the design from the research report, with the anti-self-deception
machinery baked in so it CANNOT quietly lie to you:

  1. CUSUM event sampling        -> only label bars where "something happened"
  2. Triple-barrier labeling     -> label = did take-profit hit before stop-loss?
                                    (barriers scaled by recent volatility)
  3. Meta-labeling               -> a simple primary RULE picks the side; the ML
                                    model only predicts P(that side wins)
  4. Volatility-normalized + SMC features (order blocks, FVG, sweeps, structure)
  5. Walk-forward validation with PURGING + EMBARGO -> no look-ahead leakage
  6. Out-of-sample signals run through your backtester (real fees/funding/
     slippage/intrabar stops/liquidation) and compared against a COIN-FLIP
     baseline on the SAME events
  7. A PRE-COMMITTED KILL-CRITERION that prints PASS / FAIL

The kill-criterion (yours): the model must beat the coin-flip baseline after
costs on out-of-sample data AND clear the 5x survival line. If it fails, it goes
back to research -- NOT to the demo account.

Run as-is on synthetic data (no setup). On synthetic *random* data the model
SHOULD fail the kill-criterion -- that is the harness proving it won't fool you.
Swap in real Binance klines (see honest_backtester.download_binance_klines) to
find out the truth on real BNB/BTC.

Requires: numpy, pandas, scikit-learn, (optional) lightgbm.
Put this file next to honest_backtester.py.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

from honest_backtester import (
    Strategy, Signal, CostModel, BacktestConfig, run_backtest,
    make_synthetic,
)

warnings.filterwarnings("ignore")


# ============================================================================
# 1. VOLATILITY  +  CUSUM EVENT SAMPLING
# ============================================================================

def ew_volatility(close: pd.Series, span: int = 50) -> pd.Series:
    """Per-bar volatility = EW std of log returns. The scale for everything."""
    ret = np.log(close / close.shift(1))
    return ret.ewm(span=span).std().bfill()


def cusum_events(close: pd.Series, vol: pd.Series, k: float = 5.0) -> np.ndarray:
    """
    CUSUM filter (Lopez de Prado). Triggers an event when the cumulative move
    since the last event exceeds k * (local volatility). This avoids labeling
    every single bar and cuts down on redundant, overlapping samples.
    """
    ret = np.log(close / close.shift(1)).fillna(0.0).to_numpy()
    thr = (k * vol).to_numpy()
    s_pos, s_neg = 0.0, 0.0
    events = []
    for i in range(1, len(close)):
        s_pos = max(0.0, s_pos + ret[i])
        s_neg = min(0.0, s_neg + ret[i])
        if s_pos > thr[i]:
            s_pos = 0.0
            events.append(i)
        elif s_neg < -thr[i]:
            s_neg = 0.0
            events.append(i)
    return np.array(events, dtype=int)


# ============================================================================
# 2. PRIMARY SIDE RULE  +  TRIPLE-BARRIER LABELING
# ============================================================================

def primary_side(df: pd.DataFrame, fast: int = 12, slow: int = 48) -> np.ndarray:
    """
    The PRIMARY model in meta-labeling: a simple, transparent rule that decides
    LONG (+1) or SHORT (-1). Here: price regime via EMA cross. The ML model's job
    is NOT to learn this -- it is to learn WHEN this rule is worth trusting.
    """
    ef = df["close"].ewm(span=fast, adjust=False).mean()
    es = df["close"].ewm(span=slow, adjust=False).mean()
    return np.where(ef >= es, 1, -1)


def triple_barrier_labels(df: pd.DataFrame, events: np.ndarray, sides: np.ndarray,
                          vol: pd.Series, pt_mult: float = 2.0, sl_mult: float = 1.5,
                          max_hold: int = 48) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    For each event, set a take-profit and a stop-loss barrier (scaled by
    volatility) on the side the primary rule chose, plus a time barrier.

    Label = 1 if the TAKE-PROFIT is touched before the STOP-LOSS (the primary
    call was right), else 0. Touch is detected with intrabar HIGH/LOW, and if a
    single bar could touch both, the STOP is assumed first (honest/pessimistic).

    Returns (labels, t1_bar, stop_pct, target_pct) aligned to `events`.
    """
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    n = len(df)
    v = vol.to_numpy()

    labels = np.zeros(len(events), dtype=int)
    t1 = np.zeros(len(events), dtype=int)
    stop_pct = np.zeros(len(events))
    target_pct = np.zeros(len(events))

    for j, e in enumerate(events):
        side = sides[e]
        entry = c[e]
        # floor vol so barriers never collapse to ~0
        ev = max(v[e], 1e-4)
        tp = pt_mult * ev
        sl = sl_mult * ev
        stop_pct[j] = sl
        target_pct[j] = tp

        if side == 1:  # long
            tp_price = entry * (1 + tp)
            sl_price = entry * (1 - sl)
        else:          # short
            tp_price = entry * (1 - tp)
            sl_price = entry * (1 + sl)

        end = min(e + max_hold, n - 1)
        outcome, resolved_at = 0, end
        for t in range(e + 1, end + 1):
            if side == 1:
                hit_sl = l[t] <= sl_price
                hit_tp = h[t] >= tp_price
            else:
                hit_sl = h[t] >= sl_price
                hit_tp = l[t] <= tp_price
            if hit_sl:                      # stop wins ties (pessimistic)
                outcome, resolved_at = 0, t
                break
            if hit_tp:
                outcome, resolved_at = 1, t
                break
        labels[j] = outcome
        t1[j] = resolved_at

    return labels, t1, stop_pct, target_pct


def uniqueness_weights(events: np.ndarray, t1: np.ndarray, n_bars: int) -> np.ndarray:
    """
    Lopez de Prado's idea (simplified): samples whose label windows overlap many
    other samples carry less independent information. Weight = 1 / avg concurrency
    over the sample's life. Down-weights redundant, overlapping labels in fitting.
    """
    concurrency = np.zeros(n_bars + 1)
    for e, t in zip(events, t1):
        concurrency[e:t + 1] += 1
    w = np.empty(len(events))
    for i, (e, t) in enumerate(zip(events, t1)):
        seg = concurrency[e:t + 1]
        seg = seg[seg > 0]
        w[i] = (1.0 / seg).mean() if len(seg) else 1.0
    return w / w.mean()


# ============================================================================
# 3. FEATURES  (volatility-normalized technical  +  deterministic SMC)
#    Every column at bar i uses ONLY data up to i. The label is the only
#    forward-looking object, and it is handled by purging in validation.
# ============================================================================

def compute_features(df: pd.DataFrame, vol: pd.Series,
                     use_order_flow: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    c, h, l = out["close"], out["high"], out["low"]
    v = vol.replace(0, np.nan).bfill()
    feats: List[str] = []

    def add(name, series):
        out[name] = series
        feats.append(name)

    # --- returns over multiple lookbacks, volatility-normalized ---
    for k in (1, 3, 6, 12, 24, 48):
        add(f"ret_{k}", (np.log(c / c.shift(k))) / (v * np.sqrt(k)))

    # --- volatility structure ---
    add("vol_level", v)
    add("vol_ratio", ew_volatility(c, 20) / ew_volatility(c, 100))

    # --- ATR / range ---
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    add("atr_pct", atr / c)
    add("range_pct", (h - l) / c)

    # --- RSI(14) ---
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    add("rsi_14", (100 - 100 / (1 + rs)) / 100.0)

    # --- volume z-score ---
    vol_mean = out["volume"].rolling(50).mean()
    vol_std = out["volume"].rolling(50).std().replace(0, np.nan)
    add("vol_z", (out["volume"] - vol_mean) / vol_std)

    # --- distance to recent swing high / low (vol-normalized) ---
    sw = 20
    swing_hi = h.rolling(sw).max()
    swing_lo = l.rolling(sw).min()
    add("dist_hi", (swing_hi - c) / (c * v))
    add("dist_lo", (c - swing_lo) / (c * v))

    # --- SMC: fair value gaps (3-candle imbalance), vol-normalized size ---
    fvg_up = (l - h.shift(2)).clip(lower=0) / (c * v)      # bullish gap
    fvg_dn = (l.shift(2) - h).clip(lower=0) / (c * v)      # bearish gap
    add("fvg_up", fvg_up.fillna(0))
    add("fvg_dn", fvg_dn.fillna(0))
    add("fvg_up_5", fvg_up.fillna(0).rolling(5).sum())     # recent bullish imbalance
    add("fvg_dn_5", fvg_dn.fillna(0).rolling(5).sum())

    # --- SMC: liquidity sweep (took prior swing then closed back inside) ---
    prior_hi = h.shift(1).rolling(sw).max()
    prior_lo = l.shift(1).rolling(sw).min()
    add("sweep_hi", ((h > prior_hi) & (c < prior_hi)).astype(float))   # swept highs, rejected
    add("sweep_lo", ((l < prior_lo) & (c > prior_lo)).astype(float))   # swept lows, reclaimed

    # --- SMC: market structure break (close beyond prior confirmed swing) ---
    add("bos_up", (c > prior_hi).astype(float))
    add("bos_dn", (c < prior_lo).astype(float))

    # --- displacement: body size vs recent average (impulse detector) ---
    body = (c - out["open"]).abs() / c
    add("displacement", body / body.rolling(20).mean().replace(0, np.nan))

    # --- order-flow / microstructure features (CVD always if taker-buy present;
    #     funding/OI if they were merged in) ---
    if use_order_flow:
        import order_flow
        out, of_names = order_flow.add_order_flow_features(out, v)
        feats += of_names

    out[feats] = out[feats].replace([np.inf, -np.inf], np.nan)
    return out, feats


# ============================================================================
# 4. MODEL  +  WALK-FORWARD VALIDATION  (purged + embargoed)
# ============================================================================

def make_model():
    """LightGBM if available (best tabular baseline), else sklearn HGB."""
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            reg_lambda=1.0, n_jobs=-1, verbosity=-1), "lightgbm"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.03, max_iter=300,
            l2_regularization=1.0, min_samples_leaf=40), "sklearn_hgb"


def walk_forward_predict(X: np.ndarray, y: np.ndarray, weights: np.ndarray,
                         event_bars: np.ndarray, t1: np.ndarray,
                         n_splits: int = 5, embargo_bars: int = 20):
    """
    Anchored walk-forward: for each later fold, train ONLY on earlier events whose
    label fully resolved before the test window begins (PURGE), minus an EMBARGO
    buffer. Returns out-of-sample probabilities aligned to events (NaN where the
    event was never in a test fold, e.g. the first fold).

    This is the line between research and self-deception: the model is never
    graded on data it could have peeked at.
    """
    n = len(X)
    oos = np.full(n, np.nan)
    fold = n // n_splits
    name = None
    for k in range(1, n_splits):
        lo = k * fold
        hi = (k + 1) * fold if k < n_splits - 1 else n
        test = np.arange(lo, hi)
        test_start_bar = event_bars[lo]
        # PURGE + EMBARGO: keep earlier events resolved before the test window
        train = np.where((np.arange(n) < lo) & (t1 < (test_start_bar - embargo_bars)))[0]
        if len(train) < 100 or len(np.unique(y[train])) < 2:
            continue
        model, name = make_model()
        try:
            model.fit(X[train], y[train], sample_weight=weights[train])
        except TypeError:
            model.fit(X[train], y[train])
        oos[test] = model.predict_proba(X[test])[:, 1]
    return oos, name


def fit_final_model(X: np.ndarray, y: np.ndarray, weights: np.ndarray):
    """Train on ALL events for live deployment (predict forward, never backward)."""
    model, name = make_model()
    try:
        model.fit(X, y, sample_weight=weights)
    except TypeError:
        model.fit(X, y)
    return model, name


# ============================================================================
# 5. STRATEGY  (reads precomputed out-of-sample signals -> no leakage in test)
# ============================================================================

class ModelStrategy(Strategy):
    """
    Trades the primary side ONLY when the meta-model's out-of-sample probability
    clears the threshold. Stop/target per trade = the same vol-scaled barriers
    used for labeling. Signal columns are precomputed (sig_dir/sig_stop/sig_tgt).
    """
    name = "meta_labeled_gbdt"

    def generate(self, df, i):
        d = int(df["sig_dir"].iat[i])
        if d == 0:
            return Signal(0)
        return Signal(d, float(df["sig_stop"].iat[i]), float(df["sig_tgt"].iat[i]))


def attach_signals(df: pd.DataFrame, events, sides, proba, stop_pct, target_pct,
                   threshold: float, random_dir: bool = False,
                   match_rate: Optional[float] = None, seed: int = 0) -> pd.DataFrame:
    """
    Write sig_dir / sig_stop / sig_tgt columns from out-of-sample probabilities.

    random_dir=True builds the COIN-FLIP BASELINE: same events, same barriers,
    random direction, gated to trade ~match_rate of events (so it takes a similar
    number of trades as the model). This is what the model must beat.
    """
    n = len(df)
    sig_dir = np.zeros(n)
    sig_stop = np.zeros(n)
    sig_tgt = np.zeros(n)
    rng = np.random.default_rng(seed)
    for j, e in enumerate(events):
        p = proba[j]
        if np.isnan(p):
            continue
        if random_dir:
            take = rng.random() < (match_rate if match_rate is not None else 0.5)
            direction = 1 if rng.random() < 0.5 else -1
        else:
            take = p >= threshold
            direction = sides[e]
        if take:
            sig_dir[e] = direction
            sig_stop[e] = stop_pct[j]
            sig_tgt[e] = target_pct[j]
    out = df.copy()
    out["sig_dir"], out["sig_stop"], out["sig_tgt"] = sig_dir, sig_stop, sig_tgt
    return out


# ============================================================================
# 6. VERDICT HARNESS  +  PRE-COMMITTED KILL-CRITERION
# ============================================================================

@dataclass
class KillCriterion:
    leverage: float = 5.0          # the survival line
    min_trades: int = 30           # need enough trades to mean anything
    # model must beat coin-flip on BOTH net return and profit factor, and survive:
    require_beat_coinflip: bool = True
    require_not_blown: bool = True
    require_positive_return: bool = False  # stricter optional gate


def run_pipeline(df: pd.DataFrame, threshold: float = 0.58, leverage: float = 5.0,
                 pt_mult: float = 2.0, sl_mult: float = 1.5, max_hold: int = 48,
                 cusum_k: float = 5.0, n_splits: int = 6, seed: int = 0,
                 use_order_flow: bool = False, symbol: str = "BNBUSDT",
                 fetch_funding_oi: bool = True):
    print("=" * 80)
    print("HONEST ML PIPELINE  —  meta-labeling + walk-forward + your backtester")
    if use_order_flow:
        print("  (order-flow features ON: CVD"
              + (" + funding + OI" if fetch_funding_oi else "") + ")")
    print("=" * 80)

    df = df.reset_index(drop=True)

    # ---- optionally merge funding + open interest (CVD needs no fetch) ----
    if use_order_flow and fetch_funding_oi and "open_time" in df.columns:
        import order_flow
        df = order_flow.fetch_and_merge(df, symbol=symbol, period="5m", with_oi=True)

    vol = ew_volatility(df["close"])
    sides = primary_side(df)

    # ---- events + labels ----
    events = cusum_events(df["close"], vol, k=cusum_k)
    events = events[(events > 60) & (events < len(df) - max_hold - 2)]  # need history + future
    labels, t1, stop_pct, target_pct = triple_barrier_labels(
        df, events, sides, vol, pt_mult, sl_mult, max_hold)
    weights = uniqueness_weights(events, t1, len(df))

    print(f"\nEvents sampled (CUSUM):        {len(events)}")
    print(f"Base rate P(TP before SL):     {labels.mean():.3f}  "
          f"(this is what 'no skill' looks like)")

    # ---- features ----
    feat_df, feat_names = compute_features(df, vol, use_order_flow=use_order_flow)
    X = feat_df.loc[events, feat_names].to_numpy()
    y = labels
    # impute remaining NaNs with column medians (fit on the matrix; fine for trees)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)        # all-NaN column (e.g. missing OI) -> 0
    nan_mask = np.isnan(X)
    X[nan_mask] = np.take(med, np.where(nan_mask)[1])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- walk-forward out-of-sample predictions ----
    oos, model_name = walk_forward_predict(
        X, y, weights, events, t1, n_splits=n_splits, embargo_bars=max_hold)
    tested = ~np.isnan(oos)
    print(f"Model backend:                 {model_name}")
    print(f"Out-of-sample events graded:   {tested.sum()}")
    if tested.sum() > 0:
        from sklearn.metrics import roc_auc_score
        try:
            auc = roc_auc_score(y[tested], oos[tested])
        except Exception:
            auc = float("nan")
        print(f"OOS AUC:                       {auc:.3f}  "
              f"(0.50 = coin flip; barely above is normal & usually not enough)")

    model_pass_rate = float((oos[tested] >= threshold).mean()) if tested.sum() else 0.0

    # ---- run the MODEL through the honest backtester ----
    cost = CostModel()
    df_model = attach_signals(df, events, sides, oos, stop_pct, target_pct,
                              threshold=threshold)
    cfg = BacktestConfig(leverage=leverage, use_costs=True)
    res_model = run_backtest(df_model, ModelStrategy(), cost, cfg)
    m = res_model.metrics(); m["strategy"] = f"META-MODEL @{int(leverage)}x"

    # ---- ROBUST coin-flip baseline: MANY random draws, not one lucky one ----
    # A single coin-flip run is itself random, so "beat one coin flip by 1%"
    # proves nothing -- a different random seed could beat the model. We run a
    # whole distribution of random traders and ask: is the model better than
    # random LUCK, beyond noise? (This is the multiple-testing idea, simplified.)
    n_random = 50
    rand_returns = []
    for s in range(n_random):
        df_r = attach_signals(df, events, sides, oos, stop_pct, target_pct,
                              threshold=threshold, random_dir=True,
                              match_rate=max(model_pass_rate, 0.05), seed=1000 + s)
        rand_returns.append(
            run_backtest(df_r, ModelStrategy(), cost, cfg).metrics()["net_return_%"])
    rand_returns = np.array(rand_returns, dtype=float)
    rand_median = float(np.median(rand_returns))
    rand_p95 = float(np.percentile(rand_returns, 95))

    r = {"strategy": f"coin-flip @{int(leverage)}x (median of {n_random})",
         "leverage": leverage, "trades": "~", "win_rate_%": "~",
         "net_return_%": round(rand_median, 1), "final_equity_$": "~",
         "fees_$": "~", "profit_factor": "~", "max_drawdown_%": "~",
         "account_blown": "~"}

    # same model at 100x, to keep the leverage lesson in view
    res_100 = run_backtest(df_model, ModelStrategy(), cost,
                           BacktestConfig(leverage=100, use_costs=True))
    m100 = res_100.metrics(); m100["strategy"] = "META-MODEL @100x"

    _print_rows([m, r, m100])

    # ---- CORRECTED KILL-CRITERION -------------------------------------------
    # A model you would risk capital on must, AT MINIMUM:
    #   (1) MAKE MONEY after costs -- you cannot forward-test a loser, AND
    #   (2) beat RANDOM LUCK beyond noise (better than 95% of coin-flips), AND
    #   (3) survive the leverage line, with enough trades to mean anything.
    # "Losing 1% less than a coin flip" is NOT an edge. That was the old bug.
    kc = KillCriterion(leverage=leverage)
    enough = m["trades"] >= kc.min_trades
    survived = (not m["account_blown"])
    pf = m["profit_factor"]
    profitable = (m["net_return_%"] > 0) and (pf == float("inf") or pf > 1.0)
    beats_luck = m["net_return_%"] > rand_p95

    checks = {
        f"Took >= {kc.min_trades} trades": enough,
        f"Survived the {int(leverage)}x line (not blown)": survived,
        "PROFITABLE after costs (net return > 0 AND profit factor > 1)": profitable,
        f"Beat RANDOM LUCK (return > 95th-pctile coin-flip = {rand_p95:.1f}%)": beats_luck,
    }
    verdict = enough and survived and profitable and beats_luck

    print("\n" + "-" * 80)
    print("KILL-CRITERION (corrected: PASS demands a REAL, PROFITABLE edge):")
    for label, ok in checks.items():
        print(f"   [{'PASS' if ok else 'FAIL'}]  {label}")
    print(f"\n   model net return: {m['net_return_%']}%    "
          f"coin-flip median: {rand_median:.1f}%    95th pctile: {rand_p95:.1f}%")
    print("-" * 80)
    if verdict:
        print(">>> VERDICT: PASS. Model is PROFITABLE after costs AND beats random luck")
        print("    beyond noise. Proceed to FORWARD-TEST on live (post-training) data.")
    else:
        print(">>> VERDICT: FAIL. No real edge. Back to research.")
        print("    A money-losing model is not 'almost there' -- do NOT go to demo/live.")
    print()
    return res_model, rand_returns


def _print_rows(rows):
    cols = ["strategy", "leverage", "trades", "win_rate_%", "net_return_%",
            "final_equity_$", "fees_$", "profit_factor", "max_drawdown_%",
            "account_blown"]
    w = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    head = "  ".join(c.ljust(w[c]) for c in cols)
    print("\n" + head)
    print("-" * len(head))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w[c]) for c in cols))


# ----------------------------------------------------------------------------
# LIVE INFERENCE SKETCH (how the trained model is used forward, no look-ahead)
# ----------------------------------------------------------------------------
def live_signal(feat_df: pd.DataFrame, feat_names: List[str], i: int,
                sides: np.ndarray, model, vol: pd.Series, threshold: float,
                pt_mult: float = 2.0, sl_mult: float = 1.5) -> Signal:
    """
    At the latest CLOSED bar i, build the feature row from data up to i ONLY,
    ask the model for P(primary side wins), and emit a Signal if it clears the
    threshold. This is what you'd call live on each new closed candle.
    """
    x = feat_df.loc[[i], feat_names].to_numpy()
    x = np.nan_to_num(x, nan=0.0)
    p = float(model.predict_proba(x)[0, 1])
    if p < threshold:
        return Signal(0)
    ev = max(float(vol.iat[i]), 1e-4)
    return Signal(int(sides[i]), sl_mult * ev, pt_mult * ev)


# ============================================================================
if __name__ == "__main__":
    # Run on real BNBUSDT data with order-flow features (CVD + funding + OI)
    from honest_backtester import download_binance_klines
    data = download_binance_klines("BNBUSDT", "5m", total=8000)   # ~28 days = full OI
    run_pipeline(data, symbol="BNBUSDT", use_order_flow=True)
