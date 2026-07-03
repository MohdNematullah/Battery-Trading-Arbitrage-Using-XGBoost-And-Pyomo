"""
We:
1) Select the last complete 24-hour day as the target day.
2) Train an XGBoost forecasting model on all historical data before the target day.
3) Forecast the target day's 24 hourly electricity prices.
4) Optimize battery arbitrage using the forecast prices with degradation-aware Pyomo optimization.
5) Compare:
   - Gross Forecast Profit
   - Gross Realized Profit
   - Net Forecast Profit
   - Net Realized Profit

Data:
- If prices_history.csv exists, it must have columns: timestamp, price
- Otherwise, synthetic data is generated for an out-of-the-box demo.

Dependencies:
  pip install numpy pandas matplotlib scikit-learn pyomo
  Optional (recommended open source solver):
    pip install highspy

Solver notes:
- Commercial: gurobi_direct (if you have a license)

"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyomo.environ as pyo
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error

pd.set_option("display.max_columns", None)  # show all columns
pd.set_option("display.width", None)  # auto-detect terminal width
pd.set_option("display.float_format", "{:,.3f}".format)  # consistent decimal format

# ----------------------------
# CONFIG
# ----------------------------
CSV_PATH = Path("prices_history.csv")
TIMESTAMP_COL = "timestamp"
PRICE_COL = "price"

# Battery parameters
E_MAX_MWH = 1.0
P_MAX_MW = 0.5
ROUNDTRIP_EFF = 0.90
SOC0_MWH = 0.0
DT_HOURS = 1.0

ENFORCE_TERMINAL_SOC = True
NO_SIMULTANEOUS = False  # False -> LP, True -> MILP (adds binary)
FORECAST_MODEL = "xgboost"

# Solver selection
# Recommended first try:
SOLVER_NAME = "gurobi"
# Fallbacks if the preferred solver is not available:
SOLVER_FALLBACKS = ["highs", "cbc", "glpk", "gurobi_direct", "appsi_highs"]

# ML hyperparameters (teaching-friendly defaults)
N_ESTIMATORS = 300
RANDOM_STATE = 42

# ----------------------------
# Battery Economics
# ----------------------------

BATTERY_REPLACEMENT_COST = 150000.0      # USD

BATTERY_CYCLE_LIFE = 10000               # Full cycles

BATTERY_DEGRADATION_FACTOR = 0.25

DEGRADATION_COST_PER_MWH = (

    BATTERY_DEGRADATION_FACTOR

    *

    BATTERY_REPLACEMENT_COST

    /

    (

        BATTERY_CYCLE_LIFE

        *

        E_MAX_MWH

    )

)

# ----------------------------
# OPTIMIZATION: Battery arbitrage (perfect foresight on given price list)
# ----------------------------
def _make_solver(
    solver_name: str,
    fallback_solvers: Optional[List[str]] = None,
) -> Tuple[str, Any]:
    """
    Return (chosen_solver_name, solver_instance) using the first available solver.

    Notes:
    - For gurobi_direct, we pass manage_env=True so opt.close() can release resources.
    """
  #  candidates= ['rf4','fref']
    candidates = [solver_name] + (fallback_solvers or [])
    last_err: Optional[Exception] = None

    for name in candidates:
        try:
            if name == "gurobi_direct":
                opt = pyo.SolverFactory(name, manage_env=True)
            else:
                opt = pyo.SolverFactory(name)

            if opt is not None and opt.available():
                return name, opt
        except Exception as e:
            last_err = e
            continue

    msg = (
        "No requested solver is available.\n"
        f"Tried: {candidates}\n"
        "Tips:\n"
        "  - For HiGHS via Pyomo: pip install highspy, then use solver_name='appsi_highs'\n"
        "  - For GLPK/CBC: install the solver executable and ensure it is on PATH\n"
        "  - For Gurobi: ensure a valid license and correct installation\n"
    )
    if last_err is not None:
        msg += f"\nLast solver error seen: {repr(last_err)}"
    print()
    raise RuntimeError(msg)


def solve_battery_arbitrage(
    prices: Sequence[float],
    *,
    e_max_mwh: float = 1.0,
    p_max_mw: float = 0.5,
    roundtrip_eff: float = 0.90,
    soc0_mwh: float = 0.0,
    dt_hours: float = 1.0,
    enforce_terminal_soc: bool = True,
    no_simultaneous: bool = False,      # False -> LP, True -> MILP
    solver_name: str = "appsi_highs",
    solver_fallbacks: list[str] | None = None,
    tee: bool = False,
    solver_options:  dict[str, Any] | None = None,
) -> Tuple[pyo.ConcreteModel, Any, pd.DataFrame, float, float]:
    """
    Solve the perfect foresight battery arbitrage LP/MILP.

    Objective: maximize sum_t price[t] * (p_discharge[t] - p_charge[t]) * dt

    Returns:
    Returns:
    model,
    results,
    schedule_df,
    gross_forecast_profit,
    net_forecast_profit
    """
    # Input validation
    prices = [float(p) for p in prices]
    if len(prices) == 0:
        raise ValueError("prices must contain at least 1 timestep.")
    if e_max_mwh <= 0:
        raise ValueError("e_max_mwh must be > 0.")
    if p_max_mw <= 0:
        raise ValueError("p_max_mw must be > 0.")
    if dt_hours <= 0:
        raise ValueError("dt_hours must be > 0.")
    if not (0 < roundtrip_eff <= 1.0):
        raise ValueError("roundtrip_eff must be in (0, 1].")
    if not (0 <= soc0_mwh <= e_max_mwh):
        raise ValueError("soc0_mwh must be within [0, e_max_mwh].")

    n = len(prices)

    # Common simplification: split round-trip efficiency into symmetric charge/discharge
    eta_c = math.sqrt(roundtrip_eff)
    eta_d = math.sqrt(roundtrip_eff)

    # Build Pyomo model
    m = pyo.ConcreteModel(name="battery_arbitrage")

    # Dispatch intervals: 0..n-1; SoC boundaries: 0..n
    m.T = pyo.RangeSet(0, n - 1)
    m.S = pyo.RangeSet(0, n)


    # Price parameter (mutable is useful later for rolling horizon)
    m.price = pyo.Param(m.T, initialize={t: prices[t] for t in range(n)}, mutable=True)

    # Decision variables: grid-side power (MW)
    m.p_charge = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0.0, p_max_mw))
    m.p_discharge = pyo.Var(m.T, domain=pyo.NonNegativeReals, bounds=(0.0, p_max_mw))

    # State variable: energy in battery (MWh)
    m.soc = pyo.Var(m.S, domain=pyo.NonNegativeReals, bounds=(0.0, e_max_mwh))

    # Initial SoC
    m.soc[0].fix(soc0_mwh)

    # SoC dynamics
    def soc_balance_rule(mm, t):
        return mm.soc[t + 1] == mm.soc[t] + dt_hours * (
            eta_c * mm.p_charge[t] - (1.0 / eta_d) * mm.p_discharge[t]
        )

    m.soc_balance = pyo.Constraint(m.T, rule=soc_balance_rule)

    # Terminal SoC to avoid end-of-horizon artifacts
    if enforce_terminal_soc:
        m.terminal_soc = pyo.Constraint(expr=m.soc[n] == soc0_mwh)

    # Optional realism: forbid simultaneous charge/discharge (MILP)
    if no_simultaneous:
        m.is_charging = pyo.Var(m.T, domain=pyo.Binary)
        m.charge_gate = pyo.Constraint(m.T, rule=lambda mm, t: mm.p_charge[t] <= p_max_mw * mm.is_charging[t])
        m.discharge_gate = pyo.Constraint(
            m.T, rule=lambda mm, t: mm.p_discharge[t] <= p_max_mw * (1 - mm.is_charging[t])
        )

    # Objective: maximize profit

    m.profit = pyo.Objective(
        expr=sum(

            dt_hours
            * (
                    m.price[t] * m.p_discharge[t]
                    -
                    m.price[t] * m.p_charge[t]
                    -
                    DEGRADATION_COST_PER_MWH
                    *
                    (
                            m.p_charge[t]
                            +
                            m.p_discharge[t]
                    )
            )

            for t in m.T
        ),

        sense=pyo.maximize,
    )

    # Solve
    chosen_solver, opt = _make_solver(solver_name, solver_fallbacks)

    if solver_options:
        for k, v in solver_options.items():
            opt.options[k] = v

    try:
        results = opt.solve(m, tee=tee)
    finally:
        # Release resources if supported (important for gurobi_direct with manage_env=True)
        if hasattr(opt, "close"):
            try:
                opt.close()
            except Exception:
                pass

# File-based solvers (cbc, glpk, highs,  gurobi):
# You do NOT need to call opt.close(). Your computer cleans up the background program automatically.

# Direct/Persistent solvers (gurobi_direct, appsi_highs, appsi_cplex):
# You MUST call opt.close() to shut down the background solver properly.
#
# Reason 1 (Licenses): If you don't close them inside a loop,
# your script will grab all your available Gurobi licenses and never return them.
# Eventually, you will run out of licenses and the script will fail.
#
# Reason 2 (Memory): Direct solvers use a lot of your computer's memory (RAM).
# If you create new solvers in a loop without closing the old ones,
# your computer's memory will get completely full and crash.



    # Extract solution
    rows = []
    for t in range(n):
        p_c = float(pyo.value(m.p_charge[t]))
        p_d = float(pyo.value(m.p_discharge[t]))
        soc_start = float(pyo.value(m.soc[t]))
        soc_end = float(pyo.value(m.soc[t + 1]))
        price = float(pyo.value(m.price[t]))

        net_mw = p_d - p_c
        cash = dt_hours * price * net_mw

        rows.append(
            {
                "t": t,
                "price_forecast_$perMWh": price,
                "p_charge_MW": p_c,
                "p_discharge_MW": p_d,
                "soc_start_MWh": soc_start,
                "soc_end_MWh": soc_end,
                "net_MW": net_mw,
                "cashflow_forecast_$": cash,
                "solver_used": chosen_solver,
            }
        )

    df = pd.DataFrame(rows).set_index("t")

    df["throughput_MWh"] = (
            (
                    df["p_charge_MW"]
                    +
                    df["p_discharge_MW"]
            )
            * dt_hours
    )

    df["degradation_cost_$"] = (
            df["throughput_MWh"]
            * DEGRADATION_COST_PER_MWH
    )

    gross_forecast_profit = float(
        df["cashflow_forecast_$"].sum()
    )

    net_forecast_profit = (
            gross_forecast_profit
            - float(df["degradation_cost_$"].sum())
    )

    return (
        m,
        results,
        df,
        gross_forecast_profit,
        net_forecast_profit,
    )


# ----------------------------
# DATA UTILITIES
# ----------------------------
def load_hourly_prices_from_csv(
    path: Path,
    timestamp_col: str = "timestamp",
    price_col: str = "price",
) -> pd.Series:
    """
    Load (timestamp, price) and return an hourly series.
    Resamples to hourly and interpolates small gaps to keep lag features consistent.
    """
    df = pd.read_csv(path)

    if timestamp_col not in df.columns or price_col not in df.columns:
        raise ValueError(
            f"CSV must contain columns '{timestamp_col}' and '{price_col}'. Found: {list(df.columns)}"
        )

    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    s = df.set_index(timestamp_col)[price_col].astype(float).sort_index()

    # Drop duplicate timestamps (keep last)
    s = s[~s.index.duplicated(keep="last")]

    # Hourly grid
    s = s.resample("h").mean()

    # Interpolate small gaps
    s = s.interpolate(limit=3)

    # Drop remaining NaNs
    s = s.dropna()

    return s.rename("price")



def make_synthetic_price_history(
    base_24h_curve: List[float],
    n_days: int = 120,
    seed: int = 42,
    start_date = None,
) -> pd.Series:
    """
    Synthetic hourly prices with daily pattern, weekend effect, seasonal drift,
    noise, and occasional spikes.
    """
    if len(base_24h_curve) != 24:
        raise ValueError("base_24h_curve must have length 24.")

    if start_date is None:
        today = datetime.today().replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        )

        start_date = today - timedelta(days=n_days)

    rng = np.random.default_rng(seed)
    idx = pd.date_range(
        start = start_date,
        periods = n_days * 24,
        freq="h",
    )
    prices: List[float] = []

    for t in idx:
        hour = t.hour
        dow = t.dayofweek
        day_of_year = t.dayofyear

        base = base_24h_curve[hour]
        weekend_adj = -5.0 if dow >= 5 else 0.0
        seasonal = 5.0 * math.sin(2.0 * math.pi * day_of_year / 365.0)

        noise = float(rng.normal(0.0, 3.0))
        spike = float(rng.normal(0.0, 20.0)) if float(rng.random()) < 0.02 else 0.0

        p = base + weekend_adj + seasonal + noise + spike
        p = max(-10.0, p)  # allow some negative prices, cap extremes
        prices.append(float(p))

    return pd.Series(prices, index=idx, name="price")


def split_history_and_target_day(prices: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Choose the last full 24-hour day as the target day.
    History is everything up to 23:00 of the previous day.

    Returns:
      history_prices, target_day_prices
    """
    if prices.empty:
        raise ValueError("Price series is empty.")



    day_counts = prices.groupby(prices.index.normalize()).count()
    full_days = day_counts[day_counts == 24].index

    if len(full_days) == 0:
        raise ValueError("No full 24-hour day found. Ensure you have complete hourly data.")

    target_start = pd.Timestamp(full_days.max())  # midnight
    target_end = target_start + pd.Timedelta(hours=23)
    cutoff = target_start - pd.Timedelta(hours=1)

    history = prices.loc[:cutoff]
    target_day = prices.loc[target_start:target_end]

    if len(target_day) != 24:
        raise ValueError("Target day is not 24 hours after selection. Check data continuity.")

    if len(history) < 24 * 8:
        raise ValueError("Not enough history. Need at least 8 days for lag_168 features.")

    return history, target_day


# ----------------------------
# FEATURE ENGINEERING
# ----------------------------
FEATURE_COLS = ["hour", "dow", "month", "is_weekend", "lag_24", "lag_168"]


def make_feature_frame(price_series: pd.Series) -> pd.DataFrame:
    """
    Build supervised learning data aligned to price[t].

    Features:
      - hour, day-of-week, month, is_weekend
      - lag_24  = price[t-24h]
      - lag_168 = price[t-168h]
    """
    df = price_series.to_frame("price").copy()

    df["hour"] = df.index.hour.astype(int)
    df["dow"] = df.index.dayofweek.astype(int)
    df["month"] = df.index.month.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

    df["lag_24"] = df["price"].shift(24)
    df["lag_168"] = df["price"].shift(168)

    df = df.dropna()
    return df


def make_future_features(history: pd.Series, target_start: pd.Timestamp) -> pd.DataFrame:
    """
    Build features for the 24 hours to forecast.
    Lags are pulled from history.
    """
    idx = pd.date_range(target_start, periods=24, freq="h")
    X = pd.DataFrame(index=idx)

    X["hour"] = idx.hour.astype(int)
    X["dow"] = idx.dayofweek.astype(int)
    X["month"] = idx.month.astype(int)
    X["is_weekend"] = (X["dow"] >= 5).astype(int)

    X["lag_24"] = history.reindex(idx - pd.Timedelta(hours=24)).values
    X["lag_168"] = history.reindex(idx - pd.Timedelta(hours=168)).values

    if X.isnull().any().any():
        bad = X[X.isnull().any(axis=1)].head(5)
        raise ValueError(
            "History is too short or has missing hours. Cannot form lag features.\n"
            f"Example problematic rows:\n{bad}"
        )

    return X


# ----------------------------
# ML MODEL
# ----------------------------
def make_onehot_encoder() -> OneHotEncoder:
    """
    scikit-learn compatibility:
    - Newer versions: sparse_output
    - Older versions: sparse
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def train_forecaster(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """
    Train an XGBoost day-ahead forecaster using calendar + lag features.
    """
    cat_features = ["hour", "dow", "month", "is_weekend"]
    num_features = ["lag_24", "lag_168"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", make_onehot_encoder(), cat_features),
            ("num", "passthrough", num_features),
        ],
        remainder="drop",
    )

    if FORECAST_MODEL == "rf":

        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        )

    elif FORECAST_MODEL == "xgboost":

        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )


    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )

    pipe.fit(X, y)
    return pipe


def evaluate_holdout(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, holdout_hours: int = 24 * 7) -> None:
    """
    Time-ordered holdout: last holdout_hours in history used as test.
    This avoids leakage from random shuffling in time series.
    """
    if len(X) < holdout_hours + 200:
        print("Not enough data for holdout evaluation. Skipping.")
        return

    X_train, y_train = X.iloc[:-holdout_hours], y.iloc[:-holdout_hours]
    X_test, y_test = X.iloc[-holdout_hours:], y.iloc[-holdout_hours:]

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    print(f"Holdout evaluation (last {holdout_hours} hours of history):")
    print(f"  MAE :  {mae:,.2f} $/MWh")
    print(f"  RMSE:  {rmse:,.2f} $/MWh")


# ----------------------------
# PLOTTING
# ----------------------------
def plot_module2_results(
    schedule: pd.DataFrame,
    actual_prices: pd.Series,
    forecast_prices: pd.Series,
    title: str,
) -> None:
    """
    Plot:
      1) Forecast vs actual prices
      2) Charge/discharge schedule
      3) SoC

    Uses hour-of-day x-axis (0..23) so everything aligns with the optimizer output.
    """
    hours = np.arange(24)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 8))

    ax[0].set_title(title)
    ax[0].plot(hours, actual_prices.values, label="Actual price", lw=1.5)
    ax[0].plot(hours, forecast_prices.values, label="Forecast price", lw=1.5, linestyle="--")
    ax[0].set_ylabel("Price ($/MWh)")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(loc="upper left")

    ax[1].set_title("Battery schedule (optimized on forecast)")
    ax[1].bar(hours, schedule["p_charge_MW"].values, alpha=0.5, label="Charge (MW)")
    ax[1].bar(hours, -schedule["p_discharge_MW"].values, alpha=0.5, label="Discharge (MW)")
    ax[1].axhline(0, lw=0.8)
    ax[1].set_ylabel("Power (MW)")
    ax[1].grid(True, alpha=0.3)
    ax[1].legend(loc="upper left")

    ax[2].set_title("State of charge")
    soc_vals = schedule["soc_start_MWh"].tolist() + [schedule["soc_end_MWh"].iloc[-1]]
    soc_hours = np.arange(25)
    ax[2].step(soc_hours, soc_vals, where="post")
    ax[2].set_ylabel("SoC (MWh)")
    ax[2].set_xlabel("Hour (0..23)")
    ax[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ----------------------------
# MAIN
# ----------------------------
def main() -> None:
    print("===  ML Forecast + Pyomo Battery Optimization ===")

    # 1) Load or generate data
    if CSV_PATH.exists():
        prices = load_hourly_prices_from_csv(CSV_PATH, TIMESTAMP_COL, PRICE_COL)
        print(f"Loaded {len(prices):,} hourly prices from {CSV_PATH}")
    else:
        print(f"CSV not found at {CSV_PATH}. Generating synthetic data for demo.")
        base_curve = [
            15, 10, 20, 10, 18, 28, 55, 70, 60, 28, 20, 15,
            23, 17, 14, 30, 60, 70, 55, 40, 35, 30, 25, 20
        ]
        prices = make_synthetic_price_history(base_curve, n_days=120, seed=42)
        print(f"Generated {len(prices):,} synthetic hourly prices.")

    # 2) Split into history vs target day
    print("\nDEBUG INFO")
    print("----------------------------")
    print("First timestamp :", prices.index.min())
    print("Last timestamp  :", prices.index.max())
    print("Rows            :", len(prices))
    print("Frequency       :", pd.infer_freq(prices.index))
    print("----------------------------")

    history_prices, actual_day = split_history_and_target_day(prices)
    target_start = actual_day.index[0]
    target_date = target_start.date()
    cutoff = target_start - pd.Timedelta(hours=1)

    print(f"Cutoff (model run time): {cutoff}")
    print(f"Target day (forecast day): {target_date} (24 hours)")

    # 3) Build training data
    df_train = make_feature_frame(history_prices)
    X_train = df_train[FEATURE_COLS].copy()
    y_train = df_train["price"].copy()

    # 4) Train forecaster
    print(f"Training {FORECAST_MODEL.upper()} forecaster...")
    forecaster = train_forecaster(X_train, y_train)
    print(f"Forecast model used : {FORECAST_MODEL.upper()}")

    # Optional: holdout evaluation inside history
    evaluate_holdout(forecaster, X_train, y_train, holdout_hours=24 * 7)

    # Fit on full history again (explicit for teaching)
    forecaster.fit(X_train, y_train)

    # 5) Forecast target day prices
    print("Forecasting prices for the target day...")
    X_future = make_future_features(history_prices, target_start)
    forecast_values = forecaster.predict(X_future)
    forecast_day = pd.Series(forecast_values, index=actual_day.index, name="price_forecast")

    target_mae = float(mean_absolute_error(actual_day.values, forecast_day.values))
    target_rmse = float(np.sqrt(mean_squared_error(actual_day.values, forecast_day.values)))
    forecast_bias = float((forecast_day - actual_day).mean())
    mape = (
            (
                    (
                            actual_day
                            -
                            forecast_day
                    ).abs()
                    /
                    actual_day.abs()
            )
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
            .mean()
            * 100
    )

    print(f"Target-day forecast accuracy: MAE={target_mae:,.2f} $/MWh, RMSE={target_rmse:,.2f} $/MWh")
    if forecast_bias > 0:

        bias_text = "Model tends to OVER-predict prices"

    elif forecast_bias < 0:

        bias_text = "Model tends to UNDER-predict prices"

    else:

        bias_text = "No systematic forecast bias"

    print(f"Forecast Bias      : {forecast_bias:+.2f} $/MWh ({bias_text})")

    print(f"MAPE               : {mape:.2f}%")
    if mape < 10:

        quality = "Excellent"

    elif mape < 20:

        quality = "Good"

    elif mape < 30:

        quality = "Fair"

    else:

        quality = "Poor"

    print(f"Forecast Quality   : {quality}")

    # 6) Optimize battery schedule based on forecast prices
    print("Running Pyomo optimization (planning on forecast)...")
    _, results, schedule, gross_forecast_profit, net_forecast_profit = solve_battery_arbitrage(
        prices=forecast_day,
        e_max_mwh=E_MAX_MWH,
        p_max_mw=P_MAX_MW,
        roundtrip_eff=ROUNDTRIP_EFF,
        soc0_mwh=SOC0_MWH,
        dt_hours=DT_HOURS,
        enforce_terminal_soc=ENFORCE_TERMINAL_SOC,
        no_simultaneous=NO_SIMULTANEOUS,
        solver_name=SOLVER_NAME,
        solver_fallbacks=SOLVER_FALLBACKS,
        tee=True,
    )

    battery_throughput = schedule["throughput_MWh"].sum()
    print(f"Battery Throughput        : {battery_throughput:.2f} MWh")

    equivalent_cycles = (
            battery_throughput
            /
            (2 * E_MAX_MWH)
    )

    print(f"Equivalent Full Cycles    : {equivalent_cycles:.2f}")

    battery_utilization = (
                                  battery_throughput
                                  /
                                  (24 * P_MAX_MW)
                          ) * 100

    print(f"Battery Utilization       : {battery_utilization:.1f}%")

    idle_hours = int(
        (schedule["net_MW"] == 0).sum()
    )

    print(f"Battery Idle Hours        : {idle_hours}")
    print(f"Maximum SoC               : "f"{schedule['soc_end_MWh'].max():.2f} MWh")
    print(f"Minimum SoC               : "f"{schedule['soc_end_MWh'].min():.2f} MWh")

    # 7) Realized profit when settling the same schedule at actual prices
    schedule = schedule.copy()

    schedule["equivalent_cycles"] = (
            schedule["throughput_MWh"].cumsum()
            /
            (2 * E_MAX_MWH)
    )
    schedule["price_actual_$perMWh"] = actual_day.values
    schedule["cashflow_realized_$"] = DT_HOURS * schedule["price_actual_$perMWh"] * schedule["net_MW"]
    schedule["cumulative_profit_$"] = (
        schedule["cashflow_realized_$"].cumsum()
    )
    realized_profit = float(schedule["cashflow_realized_$"].sum())
    schedule["energy_loss_MWh"] = (
            schedule["p_charge_MW"]
            * DT_HOURS
            * (1 - ROUNDTRIP_EFF)
    )

    battery_energy_loss = float(
        schedule["energy_loss_MWh"].sum()
    )

    # 8) Report
    print("\n" + "=" * 56)
    print(f"RESULTS FOR {target_date}")
    print("=" * 56)

    # Battery degradation cost
    battery_degradation_cost = float(
        schedule["degradation_cost_$"].sum()
    )

    # Gross profits

    gross_realized_profit = realized_profit

    gross_revenue = float(
        (
                schedule["p_discharge_MW"]
                * schedule["price_actual_$perMWh"]
                * DT_HOURS
        ).sum()
    )

    charging_cost = float(
        (
                schedule["p_charge_MW"]
                * schedule["price_actual_$perMWh"]
                * DT_HOURS
        ).sum()
    )

    net_realized_profit = (
            gross_realized_profit
            -
            battery_degradation_cost
    )

    # Print summary
    print(f"Gross Forecast Profit        : ${gross_forecast_profit:,.2f}")
    print(f"Gross Realized Profit        : ${gross_realized_profit:,.2f}")
    print(f"Gross Revenue                : ${gross_revenue:,.2f}")
    print(f"Charging Cost                : ${charging_cost:,.2f}")
    print(f"Battery Degradation Cost     : ${battery_degradation_cost:,.2f}")
    print(f"Battery Energy Loss          : {battery_energy_loss:.3f} MWh")
    print(f"Net Forecast Profit          : ${net_forecast_profit:,.2f}")
    print(f"Net Realized Profit          : ${net_realized_profit:,.2f}")

    revenue_efficiency = (

                                 net_realized_profit

                                 /

                                 gross_revenue

                         ) * 100

    print(f"Revenue Efficiency           : "f"{revenue_efficiency:.1f}%")

    profit_retention = (
                               net_realized_profit /
                               gross_realized_profit
                       ) * 100

    print(f"Profit Retention             : {profit_retention:.1f}%")

    # Forecast error
    gap = gross_realized_profit - gross_forecast_profit

    if gap < 0:
        print(f"Performance Gap              : ${gap:,.2f} (Forecast error reduced profit)")
    else:
        print(f"Performance Gap              : +${gap:,.2f} (Forecast outperformed expectation)")

    print("=" * 56)

    # 9) Show a snippet
    cols_show = [
        "price_forecast_$perMWh",
        "price_actual_$perMWh",
        "p_charge_MW",
        "p_discharge_MW",
        "soc_start_MWh",
        "soc_end_MWh",
        "net_MW",
        "cashflow_forecast_$",
        "cashflow_realized_$",
        "solver_used",
    ]

    print("\nSchedule (all 24 hours):")
    print(schedule[cols_show].round(3).to_string())

    schedule.to_csv(
        "battery_dispatch_results.csv"
    )

    print(
        "\nResults saved to "
        "'battery_dispatch_results.csv'"
    )

    # 10) Plot
    plot_title = f"Forecast vs Actual and Battery Plan ({target_date})"
    plot_module2_results(schedule, actual_day, forecast_day, title=plot_title)


if __name__ == "__main__":
    main()