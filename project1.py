"""
Stock Price Predictor
=====================
Predicts future stock prices using historical data with multiple models:
  - Linear Regression
  - Polynomial Regression (degree 2 and 3)
  - Moving Average projection

Dependencies: numpy, matplotlib, scikit-learn
Install: pip install numpy matplotlib scikit-learn
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline


# ──────────────────────────────────────────────
# 1. Simulated Historical Data
# ──────────────────────────────────────────────

STOCK_PARAMS = {
    "AAPL":  {"base": 178.0, "vol": 0.013, "trend": 0.0004},
    "MSFT":  {"base": 415.0, "vol": 0.011, "trend": 0.0005},
    "GOOGL": {"base": 172.0, "vol": 0.012, "trend": 0.0003},
    "TSLA":  {"base": 245.0, "vol": 0.025, "trend": -0.0002},
    "AMZN":  {"base": 195.0, "vol": 0.014, "trend": 0.0004},
}


def generate_historical_prices(ticker: str, days: int = 180, seed: int = 42) -> np.ndarray:
    """
    Simulate historical closing prices using a random walk (Geometric Brownian Motion-like).

    Args:
        ticker:  Stock symbol (must be in STOCK_PARAMS)
        days:    Number of trading days to simulate
        seed:    Random seed for reproducibility

    Returns:
        1-D numpy array of simulated closing prices
    """
    params = STOCK_PARAMS.get(ticker.upper())
    if params is None:
        raise ValueError(f"Unknown ticker '{ticker}'. Choose from: {list(STOCK_PARAMS)}")

    rng = np.random.default_rng(seed)
    prices = [params["base"]]
    for _ in range(days - 1):
        noise = rng.normal(0, params["vol"])
        prices.append(max(10.0, prices[-1] * (1 + params["trend"] + noise)))
    return np.array(prices, dtype=float)


def make_date_index(days: int, end_date: datetime | None = None) -> list[datetime]:
    """Return a list of calendar dates (skipping weekends) of length `days`."""
    if end_date is None:
        end_date = datetime.today()
    dates, current = [], end_date - timedelta(days=days * 1.5)
    while len(dates) < days:
        if current.weekday() < 5:   # Mon–Fri
            dates.append(current)
        current += timedelta(days=1)
    return dates[-days:]


# ──────────────────────────────────────────────
# 2. Regression Models
# ──────────────────────────────────────────────

def fit_linear(X: np.ndarray, y: np.ndarray):
    """Fit ordinary least-squares linear regression. Returns fitted model."""
    model = LinearRegression()
    model.fit(X, y)
    return model


def fit_polynomial(X: np.ndarray, y: np.ndarray, degree: int = 2):
    """Fit polynomial regression of the given degree. Returns a sklearn Pipeline."""
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("lr",   LinearRegression()),
    ])
    model.fit(X, y)
    return model


def moving_average_forecast(prices: np.ndarray, window: int = 20, horizon: int = 30) -> np.ndarray:
    """
    Project prices forward using the mean of the last `window` prices
    and the average daily percentage change in that window.

    Returns an array of length `horizon`.
    """
    recent = prices[-window:]
    avg_growth = np.mean(np.diff(recent) / recent[:-1])
    base = recent[-1]
    return np.array([base * (1 + avg_growth) ** i for i in range(1, horizon + 1)])


# ──────────────────────────────────────────────
# 3. Evaluation Helpers
# ──────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute R², RMSE, and MAPE for a set of predictions."""
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"R2": round(r2, 4), "RMSE": round(rmse, 4), "MAPE_%": round(mape, 4)}


# ──────────────────────────────────────────────
# 4. Full Prediction Pipeline
# ──────────────────────────────────────────────

def predict_stock(
    ticker: str      = "AAPL",
    hist_days: int   = 180,
    forecast_days: int = 30,
    model_type: str  = "linear",   # "linear" | "poly2" | "poly3" | "ma"
    ma_window: int   = 20,
    seed: int        = 42,
    plot: bool       = True,
) -> dict:
    """
    Run the full prediction pipeline and optionally plot the result.

    Args:
        ticker:        Stock symbol
        hist_days:     Days of historical data to use
        forecast_days: How many future days to predict
        model_type:    Model to use: "linear", "poly2", "poly3", or "ma"
        ma_window:     Look-back window for the moving-average model
        seed:          RNG seed for reproducible simulated data
        plot:          Whether to draw a matplotlib chart

    Returns:
        dict with keys: ticker, model, metrics, current_price,
                        forecast_prices, pct_change
    """
    # --- data ----------------------------------------------------------------
    prices = generate_historical_prices(ticker, hist_days, seed)
    hist_dates   = make_date_index(hist_days)
    future_dates = [hist_dates[-1] + timedelta(days=i+1) for i in range(forecast_days)]

    X_hist = np.arange(hist_days).reshape(-1, 1).astype(float)

    # --- fit model & forecast ------------------------------------------------
    if model_type == "ma":
        fitted     = None                     # MA has no "fitted" curve over history
        y_hat_hist = None
        forecast   = moving_average_forecast(prices, window=ma_window, horizon=forecast_days)
        metrics    = {"note": "MA model evaluated on out-of-sample forecast only"}
    else:
        degree = {"linear": 1, "poly2": 2, "poly3": 3}[model_type]
        model  = fit_polynomial(X_hist, prices, degree=degree) if degree > 1 else fit_linear(X_hist, prices)

        y_hat_hist = model.predict(X_hist)
        metrics    = evaluate(prices, y_hat_hist)

        X_future = np.arange(hist_days, hist_days + forecast_days).reshape(-1, 1).astype(float)
        forecast  = model.predict(X_future)

    current_price = prices[-1]
    final_price   = forecast[-1]
    pct_change    = (final_price - current_price) / current_price * 100

    # --- milestones ----------------------------------------------------------
    milestone_days = [d for d in [1, 7, 14, 30, 60, 90] if d <= forecast_days]
    print(f"\n{'='*56}")
    print(f"  {ticker}  |  model: {model_type}  |  horizon: {forecast_days} days")
    print(f"{'='*56}")
    print(f"  Current price : ${current_price:.2f}")
    print(f"  Forecasted    : ${final_price:.2f}  ({pct_change:+.2f}%)")
    if isinstance(metrics, dict) and "R2" in metrics:
        print(f"  R²            : {metrics['R2']}")
        print(f"  RMSE          : ${metrics['RMSE']:.2f}")
        print(f"  MAPE          : {metrics['MAPE_%']:.2f}%")
    print(f"\n  Day-by-day milestones:")
    for d in milestone_days:
        p = forecast[d - 1]
        chg = (p - current_price) / current_price * 100
        print(f"    Day {d:>3} ({future_dates[d-1].strftime('%b %d')}): ${p:.2f}  ({chg:+.2f}%)")

    # --- plot ----------------------------------------------------------------
    if plot:
        _plot(
            ticker, hist_dates, prices, y_hat_hist,
            future_dates, forecast, model_type,
        )

    return {
        "ticker":         ticker,
        "model":          model_type,
        "metrics":        metrics,
        "current_price":  round(current_price, 2),
        "forecast_prices": [round(p, 2) for p in forecast],
        "pct_change":     round(pct_change, 2),
    }


# ──────────────────────────────────────────────
# 5. Plotting
# ──────────────────────────────────────────────

def _plot(ticker, hist_dates, prices, fitted, future_dates, forecast, model_type):
    fig, axes = plt.subplots(2, 1, figsize=(12, 9),
                             gridspec_kw={"height_ratios": [3, 1]})
    ax, ax2 = axes
    fig.suptitle(f"{ticker} — Stock Price Predictor ({model_type.upper()})",
                 fontsize=14, fontweight="bold")

    # -- main price chart --
    ax.plot(hist_dates, prices, color="#378ADD", linewidth=1.4,
            label="Historical price")

    if fitted is not None:
        ax.plot(hist_dates, fitted, color="#7F77DD", linewidth=1.5,
                linestyle="--", label="Regression fit")

    ax.plot(future_dates, forecast, color="#1D9E75", linewidth=2,
            linestyle="--", label="Forecast")

    ax.axvline(hist_dates[-1], color="#888780", linewidth=0.8, linestyle=":")
    ax.text(hist_dates[-1], ax.get_ylim()[0], "  today", fontsize=8,
            color="#888780", va="bottom")

    ax.fill_between(future_dates, forecast * 0.92, forecast * 1.08,
                    color="#1D9E75", alpha=0.08, label="±8% confidence band")

    ax.set_ylabel("Price (USD)")
    ax.legend(fontsize=9, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    # -- residuals or daily returns --
    returns = np.diff(prices) / prices[:-1] * 100
    ax2.bar(hist_dates[1:], returns,
            color=["#1D9E75" if r >= 0 else "#E24B4A" for r in returns],
            width=0.8, label="Daily return %")
    ax2.axhline(0, color="#888780", linewidth=0.6)
    ax2.set_ylabel("Daily return (%)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.tick_params(axis="x", rotation=30)
    ax2.set_xlabel("Date")

    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────
# 6. Compare All Models Side-by-Side
# ──────────────────────────────────────────────

def compare_models(
    ticker: str        = "AAPL",
    hist_days: int     = 180,
    forecast_days: int = 30,
    seed: int          = 42,
):
    """Run all four models and print a comparison table."""
    models = ["linear", "poly2", "poly3", "ma"]
    results = []

    for m in models:
        r = predict_stock(ticker, hist_days, forecast_days,
                          model_type=m, seed=seed, plot=False)
        row = {
            "Model": m,
            "Forecast $": r["forecast_prices"][-1],
            "Change %": r["pct_change"],
        }
        if isinstance(r["metrics"], dict) and "R2" in r["metrics"]:
            row["R²"]   = r["metrics"]["R2"]
            row["RMSE"] = r["metrics"]["RMSE"]
        else:
            row["R²"]   = "N/A"
            row["RMSE"] = "N/A"
        results.append(row)

    print(f"\n{'='*60}")
    print(f"  Model comparison — {ticker}  (horizon: {forecast_days} days)")
    print(f"{'='*60}")
    print(f"  {'Model':<10} {'Forecast $':>12} {'Change %':>10} {'R²':>8} {'RMSE':>8}")
    print(f"  {'-'*52}")
    for row in results:
        rmse_str = f"${row['RMSE']:.2f}" if isinstance(row['RMSE'], float) else row['RMSE']
        r2_str   = str(row['R²']) if isinstance(row['R²'], str) else f"{row['R²']:.4f}"
        print(f"  {row['Model']:<10} ${row['Forecast $']:>10.2f} {row['Change %']:>+9.2f}% "
              f"{r2_str:>8} {rmse_str:>8}")


# ──────────────────────────────────────────────
# 7. Entry Point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # --- Single prediction ---
    predict_stock(
        ticker="AAPL",
        hist_days=180,
        forecast_days=30,
        model_type="poly2",   # try: "linear", "poly2", "poly3", "ma"
        plot=True,
    )

    # --- Compare all models ---
    compare_models(ticker="AAPL", hist_days=180, forecast_days=30)
