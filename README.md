# Honest Crypto Futures Backtesting & ML Pipeline

> A research project focused on building an anti-self-deception backtesting and machine learning pipeline for crypto perpetual futures.

## Project Overview
This project was built to avoid the common pitfalls of naive backtesting and self-deception in algorithmic trading. It implements:
1. **Honest Backtester** - Accounts for fees, slippage, funding, intrabar stop checks, and liquidation modeling
2. **Meta-Labeling ML Pipeline** - Uses CUSUM event sampling, triple-barrier labeling, walk-forward validation with purging/embargo, and a strict kill criterion
3. **Order-Flow Data Layer** - Real-time and historical data for CVD, funding rates, and open interest (plus a recorder for live liquidations and book imbalance)

## Key Results
- Tested on BNB/USDT 5-minute bars
- **Final Verdict: FAIL** - No profitable edge found, even with order-flow features
- This is exactly the honest answer we wanted! No self-deception, no rushing into live trading

## What You'll Find Here
- `BACKTESTING2/honest_backtester.py` - The honest backtesting engine
- `BACKTESTING2/ml_pipeline.py` - The ML pipeline with kill criterion
- `BACKTESTING2/order_flow.py` - Order-flow data layer
- `backtesting/backtest.py` - Initial backtester prototype
- `doc/` - Claude Mythos conversation logs and research notes

## How to Run
1. Install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   pip install numpy pandas scikit-learn lightgbm requests websocket-client
   ```

2. Run the pipeline on real Binance data:
   ```python
   from honest_backtester import download_binance_klines
   import ml_pipeline

   data = download_binance_klines("BNBUSDT", "5m", total=8000)
   ml_pipeline.run_pipeline(data, symbol="BNBUSDT", use_order_flow=True)
   ```

## Why This Matters
The discipline to accept a negative result is the most important skill in trading. This project proves you can build a robust research pipeline and make honest decisions, even when the market says "no". That's a huge win!

## License
MIT - Feel free to use this for your own research!
