# 📈 Stock Volatility Forecasting using LSTM (TensorFlow)

## Overview

This project forecasts **future stock market volatility** using LSTM (Long Short-Term Memory) networks built in TensorFlow. Rather than predicting prices, it targets **volatility** — a more actionable metric in financial risk analysis and quantitative trading.

---

## Objective

- Predict future stock volatility from historical market data
- Capture temporal dependencies using stacked LSTM layers
- Compare predicted vs. realized volatility visually
- Demonstrate deep learning applied to quantitative finance

---

## Dataset

Fetched via the **Yahoo Finance API** (`yfinance`).

| Field | Details |
|---|---|
| Stocks | AAPL, MSFT, TSLA |
| Date Range | 2010-01-01 to 2025-12-31 |
| Features | Close Price, Daily Returns, Rolling Volatility (21-day) |

**Volatility Definition:**

```
Volatility = Rolling Std Dev of Daily Returns
Return     = (P_t - P_{t-1}) / P_{t-1}
```

---

## Model Architecture

Built with TensorFlow/Keras:

```
LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1)
```

- **Loss:** Mean Squared Error (MSE)
- **Optimizer:** Adam

---

## Tech Stack

`Python` · `TensorFlow/Keras` · `NumPy` · `Pandas` · `Matplotlib` · `Scikit-learn` · `yfinance`

---

## Installation

```bash
git clone https://github.com/your-username/stock-volatility-lstm.git
cd stock-volatility-lstm
pip install -r requirements.txt
```

Or manually:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn yfinance
```

---

## Usage

```bash
python main.py
```

Or in Jupyter:

```bash
jupyter notebook
```

---

## Results

Performance on test data:

| Metric | Value |
|---|---|
| MAE | 0.000705 |
| RMSE | 0.001395 |

The model captures volatility clustering patterns with low error relative to the scale of the target.

Output: **Actual vs. Predicted Volatility** comparison plot.

---

## Limitations

- Volatility is inherently noisy; predictions are approximations
- Only uses price-based features — no macro indicators
- Performance varies across different market regimes

---

## Future Work

- Add technical indicators (RSI, MACD, Bollinger Bands)
- Compare against GARCH baseline models
- Walk-forward validation for more realistic backtesting
- Multi-step forecasting
- Streamlit deployment

## Acknowledgements

Yahoo Finance · TensorFlow · Open-source financial ML community
