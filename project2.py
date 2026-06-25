"""
Weather Data Analysis & Temperature Prediction
===============================================
Analyzes historical monthly temperature data and predicts future trends using:
  - Linear Regression
  - Polynomial Regression (degree 3)
  - Fourier Series (seasonal decomposition)
  - Moving Average projection

Dependencies: numpy, pandas, matplotlib, scikit-learn, scipy
Install: pip install numpy pandas matplotlib scikit-learn scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
from scipy.optimize import curve_fit


# ──────────────────────────────────────────────
# 1. Simulated Historical Weather Data
#    (Replace with real data from Open-Meteo,
#     NOAA, or ERA5 — see Section 7 below)
# ──────────────────────────────────────────────

CITY_PROFILES = {
    "Delhi":    {"mean": 25.5, "amplitude": 14.5, "phase": 0.0,       "trend": 0.03},
    "Mumbai":   {"mean": 27.2, "amplitude":  3.8, "phase": 0.3,       "trend": 0.02},
    "London":   {"mean": 11.5, "amplitude":  7.5, "phase": 0.0,       "trend": 0.02},
    "New York": {"mean": 13.0, "amplitude": 11.5, "phase": 0.0,       "trend": 0.025},
    "Sydney":   {"mean": 18.0, "amplitude":  5.5, "phase": np.pi,     "trend": 0.015},
    "Tokyo":    {"mean": 15.5, "amplitude": 10.5, "phase": 0.0,       "trend": 0.025},
}


def generate_weather_data(city: str, years: int = 3, seed: int = 42) -> pd.DataFrame:
    """
    Simulate monthly average temperature data using a sinusoidal model
    with linear warming trend and Gaussian noise.

    Args:
        city:  City name (must be in CITY_PROFILES)
        years: Number of years of historical data
        seed:  Random seed

    Returns:
        DataFrame with columns: date, temperature, month, year
    """
    if city not in CITY_PROFILES:
        raise ValueError(f"Unknown city '{city}'. Options: {list(CITY_PROFILES)}")

    p = CITY_PROFILES[city]
    rng = np.random.default_rng(seed)
    months = years * 12

    start = datetime.today() - relativedelta(months=months)
    dates = [start + relativedelta(months=i) for i in range(months)]

    temps = []
    for i in range(months):
        seasonal = p["amplitude"] * np.cos(2 * np.pi * i / 12 + p["phase"])
        trend    = p["trend"] * i / 12
        noise    = rng.normal(0, 1.5)
        temps.append(p["mean"] + seasonal + trend + noise)

    df = pd.DataFrame({
        "date":        dates,
        "temperature": np.round(temps, 2),
        "month":       [d.month for d in dates],
        "year":        [d.year  for d in dates],
    })
    return df


# ──────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-index and cyclic month encoding for regression models.

    Cyclic encoding maps month (1–12) onto a circle so that
    December and January are treated as adjacent, not 11 months apart.
    """
    df = df.copy()
    df["t"]         = np.arange(len(df), dtype=float)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


# ──────────────────────────────────────────────
# 3. Models
# ──────────────────────────────────────────────

def fit_linear(df: pd.DataFrame):
    """OLS linear regression on time index only."""
    X = df[["t"]].values
    y = df["temperature"].values
    model = LinearRegression().fit(X, y)
    return model, lambda t: model.predict(np.array(t).reshape(-1, 1))


def fit_polynomial(df: pd.DataFrame, degree: int = 3):
    """Polynomial regression of given degree on time index."""
    X = df[["t"]].values
    y = df["temperature"].values
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=True)),
        ("lr",   LinearRegression()),
    ]).fit(X, y)
    return pipe, lambda t: pipe.predict(np.array(t).reshape(-1, 1))


def fit_fourier(df: pd.DataFrame, harmonics: int = 3):
    """
    Fit a Fourier series with `harmonics` terms plus a linear trend.

    Model: y(t) = a0 + b*t + sum_h [A_h*cos(2πht/12) + B_h*sin(2πht/12)]
    """
    n  = len(df)
    t  = df["t"].values
    y  = df["temperature"].values

    def fourier_model(t, *params):
        a0, b = params[0], params[1]
        result = a0 + b * t
        for h in range(harmonics):
            A = params[2 + 2*h]
            B = params[3 + 2*h]
            result += A * np.cos(2 * np.pi * (h+1) * t / 12)
            result += B * np.sin(2 * np.pi * (h+1) * t / 12)
        return result

    p0 = [y.mean(), 0.0] + [1.0, 0.0] * harmonics
    popt, _ = curve_fit(fourier_model, t, y, p0=p0, maxfev=10000)

    return popt, lambda t_new: fourier_model(np.array(t_new), *popt)


def moving_average_forecast(df: pd.DataFrame, window: int = 24, horizon: int = 12) -> np.ndarray:
    """
    Project temperatures using average monthly change over the last `window` months.
    """
    recent = df["temperature"].values[-window:]
    mean   = recent.mean()
    diffs  = np.diff(recent)
    avg_diff = diffs.mean()
    return np.array([mean + avg_diff * (i+1) for i in range(horizon)])


# ──────────────────────────────────────────────
# 4. Evaluation
# ──────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return R², RMSE, MAE, and MAPE."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    r2   = float(r2_score(y_true, y_pred))
    return {
        "R2":     round(r2,   4),
        "RMSE":   round(rmse, 3),
        "MAE":    round(mae,  3),
        "MAPE_%": round(mape, 3),
    }


# ──────────────────────────────────────────────
# 5. Full Pipeline
# ──────────────────────────────────────────────

def analyze_weather(
    city: str          = "Delhi",
    years: int         = 3,
    forecast_months: int = 12,
    model_type: str    = "fourier",   # "linear" | "poly" | "fourier" | "ma"
    seed: int          = 42,
    plot: bool         = True,
) -> dict:
    """
    Full weather analysis and prediction pipeline.

    Args:
        city:            City name
        years:           Years of historical data to use
        forecast_months: How many months ahead to predict
        model_type:      Regression model: "linear", "poly", "fourier", or "ma"
        seed:            RNG seed
        plot:            Whether to show a matplotlib plot

    Returns:
        dict with historical data, forecast, and metrics
    """
    df      = generate_weather_data(city, years, seed)
    df      = add_features(df)
    n       = len(df)
    t_hist  = df["t"].values
    y_hist  = df["temperature"].values
    mean_temp = y_hist.mean()

    t_future = np.arange(n, n + forecast_months, dtype=float)
    future_dates = [df["date"].iloc[-1] + relativedelta(months=i+1)
                    for i in range(forecast_months)]

    # fit + forecast
    if model_type == "linear":
        _, pred_fn   = fit_linear(df)
        fitted       = pred_fn(t_hist)
        forecast     = pred_fn(t_future)
        metrics      = evaluate(y_hist, fitted)

    elif model_type == "poly":
        _, pred_fn   = fit_polynomial(df, degree=3)
        fitted       = pred_fn(t_hist)
        forecast     = pred_fn(t_future)
        metrics      = evaluate(y_hist, fitted)

    elif model_type == "fourier":
        _, pred_fn   = fit_fourier(df)
        fitted       = pred_fn(t_hist)
        forecast     = pred_fn(t_future)
        metrics      = evaluate(y_hist, fitted)

    elif model_type == "ma":
        fitted       = None
        forecast     = moving_average_forecast(df, window=min(24, n),
                                               horizon=forecast_months)
        metrics      = {"note": "MA model: no historical fit curve"}

    else:
        raise ValueError(f"Unknown model '{model_type}'")

    anomalies = y_hist - mean_temp

    # print summary
    print(f"\n{'='*58}")
    print(f"  {city}  |  model: {model_type}  |  forecast: {forecast_months} months")
    print(f"{'='*58}")
    print(f"  Historical mean temp : {mean_temp:.1f}°C")
    print(f"  Latest recorded temp : {y_hist[-1]:.1f}°C")
    print(f"  Avg forecast temp    : {forecast.mean():.1f}°C")
    print(f"  Forecast anomaly     : {forecast.mean()-mean_temp:+.1f}°C vs mean")
    if "R2" in metrics:
        print(f"\n  R²   : {metrics['R2']}")
        print(f"  RMSE : {metrics['RMSE']}°C")
        print(f"  MAE  : {metrics['MAE']}°C")
        print(f"  MAPE : {metrics['MAPE_%']}%")

    milestones = [m for m in [1, 3, 6, 12, 18, 24] if m <= forecast_months]
    print(f"\n  Monthly forecast:")
    for m in milestones:
        p    = forecast[m - 1]
        d    = future_dates[m - 1]
        diff = p - mean_temp
        print(f"    {d.strftime('%b %Y')}  →  {p:.1f}°C  ({diff:+.1f}°C vs mean)")

    if plot:
        _plot(city, df, fitted, future_dates, forecast, anomalies, model_type)

    return {
        "city":           city,
        "model":          model_type,
        "metrics":        metrics,
        "historical_df":  df,
        "forecast":       list(np.round(forecast, 2)),
        "forecast_dates": future_dates,
        "anomalies":      list(np.round(anomalies, 2)),
    }


# ──────────────────────────────────────────────
# 6. Plotting
# ──────────────────────────────────────────────

def _plot(city, df, fitted, future_dates, forecast, anomalies, model_type):
    fig = plt.figure(figsize=(13, 10))
    gs  = fig.add_gridspec(3, 1, height_ratios=[3, 1.2, 1.2], hspace=0.45)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    fig.suptitle(f"{city} — Temperature Analysis ({model_type.upper()})",
                 fontsize=14, fontweight="bold")

    # ── Temperature forecast ──
    ax1.plot(df["date"], df["temperature"], color="#378ADD",
             linewidth=1.4, label="Historical temperature")
    if fitted is not None:
        ax1.plot(df["date"], fitted, color="#7F77DD",
                 linewidth=1.5, linestyle="--", label="Regression fit")
    ax1.plot(future_dates, forecast, color="#D85A30",
             linewidth=2, linestyle="--", label="Forecast")
    ax1.fill_between(future_dates,
                     np.array(forecast) - 2, np.array(forecast) + 2,
                     color="#D85A30", alpha=0.1, label="±2°C band")
    ax1.axvline(df["date"].iloc[-1], color="#888780", linewidth=0.8, linestyle=":")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(fontsize=9, loc="upper left")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", linewidth=0.4, alpha=0.5)

    # ── Monthly anomalies ──
    colors = ["#D85A30" if a >= 0 else "#378ADD" for a in anomalies]
    ax2.bar(df["date"], anomalies, color=colors, width=20)
    ax2.axhline(0, color="#888780", linewidth=0.6)
    ax2.set_ylabel("Anomaly (°C)")
    ax2.set_title("Monthly temperature anomalies", fontsize=10)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", linewidth=0.4, alpha=0.5)

    # ── Monthly box distribution ──
    monthly = {m: df[df["month"] == m]["temperature"].values for m in range(1, 13)}
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    bp = ax3.boxplot([monthly[m] for m in range(1, 13)],
                     patch_artist=True,
                     medianprops={"color": "#D85A30", "linewidth": 1.5})
    for patch in bp["boxes"]:
        patch.set_facecolor("#E6F1FB")
        patch.set_edgecolor("#378ADD")
        patch.set_linewidth(0.8)
    ax3.set_xticks(range(1, 13))
    ax3.set_xticklabels(month_names, fontsize=9)
    ax3.set_ylabel("Temperature (°C)")
    ax3.set_title("Monthly temperature distribution", fontsize=10)
    ax3.grid(axis="y", linewidth=0.4, alpha=0.5)

    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────
# 7. Compare All Models
# ──────────────────────────────────────────────

def compare_models(city: str = "Delhi", years: int = 3,
                   forecast_months: int = 12, seed: int = 42):
    """Run all four models and print a side-by-side comparison."""
    models = ["linear", "poly", "fourier", "ma"]
    rows   = []
    for m in models:
        r = analyze_weather(city, years, forecast_months, m, seed, plot=False)
        avg_fc = np.mean(r["forecast"])
        row = {"Model": m, "Avg forecast (°C)": round(avg_fc, 1)}
        if "R2" in r["metrics"]:
            row["R²"]     = r["metrics"]["R2"]
            row["RMSE"]   = r["metrics"]["RMSE"]
            row["MAE"]    = r["metrics"]["MAE"]
        else:
            row["R²"] = row["RMSE"] = row["MAE"] = "N/A"
        rows.append(row)

    print(f"\n{'='*62}")
    print(f"  Model comparison — {city}  (horizon: {forecast_months} months)")
    print(f"{'='*62}")
    print(f"  {'Model':<10} {'Avg °C':>10} {'R²':>8} {'RMSE':>8} {'MAE':>8}")
    print(f"  {'-'*54}")
    for row in rows:
        print(f"  {row['Model']:<10} {row['Avg forecast (°C)']:>9}°C "
              f"{str(row['R²']):>8} {str(row['RMSE']):>8} {str(row['MAE']):>8}")


# ──────────────────────────────────────────────
# 8. Using Real Data (Open-Meteo API)
# ──────────────────────────────────────────────

def load_real_weather(lat: float, lon: float, years: int = 3) -> pd.DataFrame:
    """
    Fetch real historical monthly temperature data from Open-Meteo (free, no key).

    Args:
        lat, lon: Coordinates  (e.g. Delhi: 28.6, 77.2)
        years:    Years of data to fetch

    Returns:
        DataFrame with columns: date, temperature
    """
    try:
        import requests
    except ImportError:
        raise ImportError("pip install requests")

    end   = datetime.today()
    start = end - relativedelta(years=years)
    url   = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start.strftime('%Y-%m-%d')}"
        f"&end_date={end.strftime('%Y-%m-%d')}"
        "&daily=temperature_2m_mean&timezone=auto"
    )
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    data = r.json()

    df = pd.DataFrame({
        "date":        pd.to_datetime(data["daily"]["time"]),
        "temperature": data["daily"]["temperature_2m_mean"],
    }).dropna()

    # resample to monthly mean
    df = df.set_index("date").resample("MS").mean().reset_index()
    df["month"] = df["date"].dt.month
    df["year"]  = df["date"].dt.year
    return df


# ──────────────────────────────────────────────
# 9. Entry Point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # Single-city analysis with Fourier model
    analyze_weather(
        city="Delhi",
        years=3,
        forecast_months=12,
        model_type="fourier",   # best for seasonal data
        plot=True,
    )

    # Compare all four models
    compare_models(city="Delhi", years=3, forecast_months=12)

    # To use real data from Open-Meteo instead of simulated:
    # df_real = load_real_weather(lat=28.6, lon=77.2, years=3)
    # print(df_real.head())
