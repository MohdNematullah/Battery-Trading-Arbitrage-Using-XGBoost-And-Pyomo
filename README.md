# 🔋 Battery Trading Arbitrage using XGBoost & Pyomo

<p align="center">

![Python](https://img.shields.io/badge/Python-3.14+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Forecasting-orange?style=for-the-badge)
![Pyomo](https://img.shields.io/badge/Pyomo-Optimization-blue?style=for-the-badge)
![Gurobi](https://img.shields.io/badge/Gurobi-Solver-red?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-success?style=for-the-badge)
![Energy](https://img.shields.io/badge/Energy-BESS-green?style=for-the-badge)

</p>

<p align="center">
<img src="assets/battery_arbitrage_results.png" width="1000">
</p>

<p align="center">
<b>Forecasted Electricity Prices • Optimized Battery Dispatch • State of Charge (SoC)</b>
</p>

---

# Overview

This project demonstrates an **end-to-end Battery Energy Storage System (BESS) trading workflow** by combining **Machine Learning** with **Mathematical Optimization**.

Unlike traditional deterministic battery arbitrage models that assume perfect knowledge of future electricity prices, this project first forecasts the next day's hourly electricity prices using **XGBoost**, and then optimizes the battery charging and discharging schedule using **Pyomo**.

The optimization explicitly incorporates **battery degradation cost**, allowing both **gross** and **net** trading profit to be evaluated.

The project therefore combines two major disciplines:

- Machine Learning
- Energy System Optimization

into a single workflow.

---

# Project Highlights

✅ Day-ahead electricity price forecasting using XGBoost

✅ Feature engineering using calendar features and lag features

✅ Battery dispatch optimization using Pyomo

✅ Battery degradation cost modelling

✅ Automatic solver selection

✅ Forecast accuracy evaluation

✅ Gross vs Net Profit comparison

✅ Battery utilization analysis

✅ State of Charge tracking

✅ Complete visualization

---

# Workflow

```text
Historical Electricity Prices
            │
            ▼
     Feature Engineering
            │
            ▼
      XGBoost Forecaster
            │
            ▼
 Forecasted Electricity Prices
            │
            ▼
   Pyomo Optimization Model
            │
            ▼
Optimal Battery Dispatch Schedule
            │
            ▼
Battery Performance Evaluation
            │
            ├──────────────┐
            ▼              ▼
 Gross Profit        Net Profit
            │
            ▼
Visualization & Performance Metrics
```

---

# Why this project?

Battery Energy Storage Systems (BESS) are becoming one of the most important technologies for integrating renewable energy into electricity markets.

A battery generates revenue by purchasing electricity when prices are relatively low, storing that energy, and selling it back to the grid during periods of higher prices.

The challenge is that future electricity prices are unknown.

This project addresses that challenge by combining:

- Machine Learning for electricity price forecasting
- Mathematical Optimization for battery scheduling

instead of assuming perfect foresight.

The resulting workflow better represents how battery trading decisions are made in practice.

---

# Project Architecture

```text
                  Historical Prices
                          │
                          ▼
                Data Preprocessing
                          │
                          ▼
                Feature Engineering
                          │
                          ▼
                 XGBoost Forecast Model
                          │
                          ▼
              Forecasted Electricity Prices
                          │
                          ▼
                Pyomo Optimization Model
                          │
       ┌──────────────────┴──────────────────┐
       ▼                                     ▼
Battery Dispatch                    Battery SoC
       │                                     │
       └──────────────────┬──────────────────┘
                          ▼
                 Battery Degradation
                          │
                          ▼
                Gross / Net Profit
                          │
                          ▼
              Tables + Figures + CSV
```

---

# Repository Structure

```text
BTA/
│
├── assets/
│   └── battery_arbitrage_results.png
│
├── battery_trading_arbitrage_XGBoost.py
│
├── battery_dispatch_results.csv
│
├── README.md
│
└── LICENSE
```

---

# Key Features

## Machine Learning

- XGBoost Regression
- Time-series feature engineering
- Calendar features
- Lag features
- Holdout evaluation
- MAE
- RMSE
- MAPE
- Forecast Bias

---

## Optimization

- Linear Programming (LP)

Optional

- Mixed Integer Linear Programming (MILP)

using binary variables to prevent simultaneous charging and discharging.

---

## Battery Model

The optimization includes

- Battery capacity constraints
- Charging power limits
- Discharging power limits
- Round-trip efficiency
- Initial State of Charge
- Terminal State of Charge
- Battery throughput calculation
- Equivalent full cycles
- Battery utilization
- Battery degradation cost

---

## Outputs

The project automatically generates

- Forecasted electricity prices
- Actual electricity prices
- Optimal battery schedule
- Battery State of Charge
- Battery throughput
- Gross forecast profit
- Gross realized profit
- Net forecast profit
- Net realized profit
- Revenue efficiency
- Performance gap
- CSV results
- Visualization

---

# Example Output

The project produces

- Electricity price forecast vs actual prices
- Battery charging/discharging schedule
- Battery State of Charge
- Forecast accuracy metrics
- Trading performance metrics
- Battery health metrics

An example output generated by this project is shown at the top of this README.

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Battery-Trading-Arbitrage.git
cd Battery-Trading-Arbitrage
```

---

## 2. Create a virtual environment (Optional)

### Using uv (Recommended)

```bash
uv venv
```

Activate the environment:

**Windows**

```powershell
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

---

## 3. Install dependencies

### Using uv (Recommended)

```bash
uv add numpy pandas matplotlib pyomo scikit-learn xgboost gurobipy
```

or

### Using pip

```bash
pip install numpy pandas matplotlib pyomo scikit-learn xgboost gurobipy
```

---

# Running the Project

Run the script:

```bash
python battery_trading_arbitrage_XGBoost.py
```

The project will automatically:

- Load historical electricity prices (if available)
- Generate synthetic data when no CSV is provided
- Train the XGBoost forecasting model
- Forecast the next 24-hour electricity prices
- Optimize the battery dispatch schedule using Pyomo
- Evaluate forecast accuracy
- Calculate gross and net profits
- Save the dispatch results as a CSV
- Display visualization plots

---

# Input Data

If `prices_history.csv` exists, it should contain:

| Column | Description |
|---------|-------------|
| `timestamp` | Date & time |
| `price` | Electricity price ($/MWh) |

If the CSV is not available, the project automatically generates a synthetic electricity price dataset for demonstration purposes.

---

# Solver Selection

The optimization automatically attempts the configured solver and falls back to other supported solvers if needed.

Default priority:

1. Gurobi
2. HiGHS
3. CBC
4. GLPK

The example results shown in this repository were generated using **Gurobi**.

---

# Reproducibility

When synthetic data is used, the start date is generated relative to the current execution date.

Therefore, the selected target day changes depending on when the script is executed.

For fully reproducible experiments, provide your own `prices_history.csv` dataset or specify a fixed synthetic start date in the code.

# Optimization & Forecasting

## Electricity Price Forecasting

The project uses **XGBoost** to forecast the next 24 hours of electricity prices before optimization.

### Feature Engineering

The forecasting model is trained using historical electricity prices together with calendar-based and lag-based features.

**Calendar Features**

- Hour of day
- Day of week
- Month
- Weekend indicator

**Lag Features**

- Previous 24-hour price
- Previous 168-hour (7-day) price

### Forecast Evaluation

Forecast performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Forecast Bias

---

# Battery Optimization

The forecasted electricity prices are passed to a **Pyomo-based Linear Programming (LP)** optimization model that determines the optimal battery charging and discharging schedule.

The optimization considers:

- Electricity price forecast
- Battery energy capacity
- Maximum charging power
- Maximum discharging power
- Round-trip efficiency
- Initial State of Charge (SoC)
- Optional terminal State of Charge
- Battery degradation cost
- Optional LP/MILP formulation

The objective is to maximize the **net battery trading profit** while respecting all operational constraints.

---

# Battery Degradation

Unlike traditional battery arbitrage models, this project explicitly includes **battery degradation cost** in the optimization objective.

Battery degradation is estimated using a throughput-based cost model, allowing the optimizer to balance short-term trading revenue against long-term battery wear.

The project reports both:

- Gross Forecast Profit
- Net Forecast Profit
- Gross Realized Profit
- Net Realized Profit

This provides a more realistic assessment of battery trading performance.

---

# Optimization Outputs

The optimization produces:

- Optimal charging schedule
- Optimal discharging schedule
- Battery State of Charge (SoC)
- Battery throughput
- Equivalent full cycles
- Battery utilization
- Battery degradation cost
- Revenue efficiency
- Profit retention
- Performance gap
- Dispatch results exported to CSV

---

# Visualization

The project automatically generates three visualizations:

1. Forecast vs Actual Electricity Prices
2. Battery Charging & Discharging Schedule
3. Battery State of Charge (SoC)

These plots provide an intuitive understanding of forecasting accuracy and battery operation over the optimization horizon.

# Example Results

The project reports both forecasting and trading performance, including:

| Metric | Description |
|---------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Square Error |
| MAPE | Mean Absolute Percentage Error |
| Forecast Bias | Average forecast error |
| Gross Forecast Profit | Profit using forecasted prices |
| Gross Realized Profit | Profit using actual prices |
| Net Forecast Profit | Gross profit after degradation cost |
| Net Realized Profit | Realized profit after degradation cost |
| Revenue Efficiency | Forecast vs. realized revenue |
| Profit Retention | Percentage of profit retained after degradation |

---

# Generated Outputs

After execution, the project generates:

- Battery dispatch schedule (`battery_dispatch_results.csv`)
- Forecast performance metrics
- Trading performance summary
- Battery utilization statistics
- Electricity price visualization
- Battery dispatch visualization
- State of Charge (SoC) visualization

---

# Technologies Used

- Python
- XGBoost
- Pyomo
- Gurobi
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

---

# Assumptions

The current implementation assumes:

- Deterministic battery optimization
- Day-ahead electricity price forecasting
- Fixed battery efficiency
- Throughput-based battery degradation cost
- Single battery system
- Single electricity market
- No ancillary service participation
- No network constraints

---

# Future Improvements

Potential extensions include:

- Rolling horizon optimization
- Intraday electricity markets
- Probabilistic price forecasting
- Solar + Battery optimization
- Wind + Battery optimization
- Reinforcement Learning dispatch
- Multi-market participation
- Battery State of Health (SoH) modelling
- Carbon-aware battery scheduling

---

# License

This project is licensed under the **MIT License**.

---
