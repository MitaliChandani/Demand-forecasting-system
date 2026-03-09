# ⚡ DemandIQ — Retail Demand Forecasting System
### B.Tech Major Project | Production-Level Machine Learning Application

---

## 📁 Project Structure

```
demand_forecasting/
│
├── app.py                          # 🚀 Main Streamlit dashboard (entry point)
│
├── data/
│   ├── __init__.py
│   └── data_generator.py          # Synthetic retail dataset generator
│
├── models/
│   ├── __init__.py
│   ├── models.py                  # All 7 forecasting model classes
│   └── forecast_engine.py        # Central orchestration layer
│
├── utils/
│   ├── __init__.py
│   ├── preprocessor.py            # Cleaning + feature engineering pipeline
│   ├── evaluator.py               # Metrics (MAE, RMSE, MAPE, sMAPE, R², MASE)
│   └── visualizations.py         # Plotly chart builders
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip or conda

### Step 1: Clone / extract the project
```bash
cd demand_forecasting
```

### Step 2: Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

> **Note on Prophet**: If `prophet` installation fails, run:
> ```bash
> conda install -c conda-forge prophet
> ```
> The system works without Prophet — it gracefully disables unavailable models.

### Step 4: Run the dashboard
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🧠 Models Implemented

| # | Model | Type | Library |
|---|---|---|---|
| 1 | Moving Average | Baseline | NumPy |
| 2 | Exponential Smoothing | Statistical | statsmodels |
| 3 | SARIMA | Statistical | statsmodels |
| 4 | Random Forest | ML | scikit-learn |
| 5 | XGBoost | ML (Gradient Boosting) | xgboost |
| 6 | LightGBM | ML (Gradient Boosting) | lightgbm |
| 7 | Prophet | Meta/Bayesian | prophet |

---

## 📊 Dataset Schema

| Column | Type | Description |
|---|---|---|
| Date | datetime | Daily timestamp |
| Product_ID | string | Product identifier (PROD_001…) |
| Store_ID | string | Store identifier (STORE_01…) |
| Sales | float | Daily units sold (target variable) |
| Price | float | Product price on that day |
| Promotion | int (0/1) | Whether promotion was active |
| Holiday | int (0/1) | Whether it was a holiday |

The synthetic generator creates **3+ years of data** with:
- Realistic weekly + annual seasonality
- Linear trend component
- Price elasticity (higher price → lower demand)
- Promotion uplift (~35%)
- Holiday uplift (~50%)
- Gaussian noise

---

## 🔬 Feature Engineering

The `DataPreprocessor` generates:

### Temporal Features
- year, month, quarter, week, dayofweek, dayofyear, is_weekend

### Fourier Features (Seasonality Encoding)
- sin/cos terms for weekly (7-day) and annual (365-day) cycles
- Avoids the pitfall of treating month as a linear variable

### Lag Features
- lag_1, lag_7, lag_14, lag_30 (previous sales values)

### Rolling Window Features
- rolling_mean_7/14/30 (short & long-term moving averages)
- rolling_std_7/14/30 (demand volatility)

### Price Features
- price_log (log transform to normalize price distribution)
- price_promo (interaction: price × promotion flag)

---

## 📈 Evaluation Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| MAE | mean(|y - ŷ|) | Average error in original units |
| RMSE | √mean((y - ŷ)²) | Penalises large errors |
| MAPE | mean(|y-ŷ|/y) × 100 | Percentage error (scale-free) |
| sMAPE | mean(|y-ŷ|/((|y|+|ŷ|)/2)) × 100 | Symmetric, handles zero actuals |
| R² | 1 - SS_res/SS_tot | Variance explained (1 = perfect) |
| MASE | MAE / naive_MAE | Scaled vs naïve baseline |

---

## 🎛️ Dashboard Features

### Sidebar
- Upload custom CSV or use sample data
- Select Product & Store
- Select forecast model
- Choose horizon: 7 / 14 / 30 / 60 / 90 days
- Multi-model comparison selector

### Tab 1 — Historical
- Interactive sales line chart with 7-day MA overlay
- Outlier markers (IQR or Z-score detection)
- Monthly aggregation table
- Promo vs non-promo sales comparison

### Tab 2 — Forecast
- Forecast line + 95% confidence interval ribbon
- Evaluation metrics (MAE, RMSE, MAPE, R²)
- Forecast table with CI bounds
- **Download forecast as CSV**
- Feature importance chart (ML models)

### Tab 3 — Model Comparison
- Multi-model overlay forecast chart
- Bar chart comparison on any selected metric
- Full metrics table (highlighted best performers)
- Model selection rationale table

### Tab 4 — Decomposition
- Trend + seasonality + residual decomposition
- Autocorrelation function (ACF) plot with significance bands

### Tab 5 — Outliers
- Box plot distribution
- Annotated time series with outlier markers
- Switchable detection method (IQR / Z-score)

### Tab 6 — Scenario Simulation
- Adjust price, promotion, holiday for future period
- Compare baseline vs scenario forecast
- Total demand impact delta with percentage lift

---

## 🧩 Design Patterns Used

| Pattern | Where Applied |
|---|---|
| **Facade** | `ForecastEngine` hides all model complexity behind one API |
| **Strategy** | Each model class is interchangeable via same interface |
| **Factory** | `get_available_models()` discovers models at runtime |
| **Pipeline** | `DataPreprocessor` chains clean → engineer → split |
| **Data Container** | `ForecastResult` is a typed dataclass for forecast output |

---

## 📌 Model Selection Reasoning

**Moving Average** — used as a baseline. If advanced models can't beat it, something is wrong.

**Exponential Smoothing (Holt-Winters)** — classical time-series model that explicitly models level, trend, and seasonality. Good for business forecasting where interpretability matters.

**SARIMA** — extends ARIMA with seasonal differencing. Best when the autocorrelation structure is well-defined. Captures short-term memory of the series.

**Random Forest** — tree-based ensemble that handles non-linear feature interactions and is robust to outliers. Feature importance provides explainability. Good middle ground between accuracy and interpretability.

**XGBoost** — gradient boosting with L1/L2 regularisation. State-of-the-art for tabular forecasting. Quantile regression provides native CI. Best for production accuracy.

**LightGBM** — leaf-wise boosting, faster than XGBoost on large datasets. Same accuracy profile with lower memory footprint. Preferred for large-scale retail data.

**Prophet** — Facebook's Bayesian structural time-series model. Automatically detects seasonality and changepoints. Best for business datasets with strong weekly/yearly seasonality and irregular events.

---

## 🎓 Academic Notes

- Train-test split is **chronological** (no data leakage) — critical for time-series
- Cross-validation uses **walk-forward** scheme (TimeSeriesSplit) not k-fold
- Confidence intervals are model-specific:
  - Statistical models: analytical CIs from model fit
  - Random Forest: percentile of tree ensemble predictions
  - XGBoost/LightGBM: quantile regression (5th, 95th percentile)
  - Prophet: native Bayesian uncertainty intervals
- All models are serialized with `pickle` for persistence

---

*Built with Python 3.11 · Streamlit 1.32 · Scikit-learn · XGBoost · LightGBM · Prophet · Plotly*
