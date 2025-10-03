#!/usr/bin/env python3
"""
Nyxion Labs — Demand Forecasting (Stores × Items, daily) with training updates & plot saving

Quick start (CLI):
  1) pip install -U "pandas>=2.0.0" "numpy>=1.26.0" "scikit-learn>=1.4.0" "joblib>=1.3.0" "tqdm>=4.66.0" "matplotlib>=3.8.0"
  2) Place Kaggle 'train.csv' (date,store,item,sales) in this folder OR use your own CSV.
  3) Train + eval:
       python forecast_demo.py --data ./train.csv --train
  4) Forecast next 90 days and save plot for Store 1, Item 1:
       python forecast_demo.py --data ./train.csv --forecast 90 \
         --plot-store 1 --plot-item 1 --plot-out store1_item1_forecast.png

Optional API:
  pip install fastapi uvicorn pydantic
  python forecast_demo.py --serve
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# ---- Optional server bits ----------------------------------------------------
try:
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn
    FASTAPI_OK = True
except Exception:
    FASTAPI_OK = False

# ---- Plotting ----------------------------------------------------------------
# (Matplotlib only; no seaborn; no explicit colors)
import matplotlib
matplotlib.use("Agg")  # safe for headless servers
import matplotlib.pyplot as plt

# ---- JSON-safe helper --------------------------------------------------------
def to_py(obj):
    """Recursively convert NumPy scalars/arrays to plain Python types for JSON."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(x) for x in obj]
    return obj

# ---- Config ------------------------------------------------------------------
RANDOM_STATE = 42
LAGS = [7, 14, 30, 90]
ROLL_WINDOWS = [7, 30]

# ---- Logging helpers ---------------------------------------------------------
def log(msg: str):
    print(f"[FORECASTER] {msg}", flush=True)

def log_kv(k: str, v: Any):
    print(f"[FORECASTER] {k}: {v}", flush=True)

# ---- Feature engineering -----------------------------------------------------
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df columns: date (datetime64), store (int), item (int), sales (float)
    Returns a new DF with engineered time-series features.
    Uses transform-based rolling to avoid index quirks.
    """
    df = df.sort_values(["store", "item", "date"]).copy()

    # Calendar features
    df["dayofweek"] = df["date"].dt.dayofweek.astype(np.int16)
    df["quarter"] = df["date"].dt.quarter.astype(np.int16)
    df["month"] = df["date"].dt.month.astype(np.int16)
    df["year"] = df["date"].dt.year.astype(np.int16)
    df["dayofyear"] = df["date"].dt.dayofyear.astype(np.int16)
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(np.int16)

    # Lags per (store, item)
    grp = df.groupby(["store", "item"], observed=True)
    for lag in LAGS:
        df[f"sales_lag_{lag}"] = grp["sales"].shift(lag).astype("float32")

    # Rolling stats (causal; shift 1 to use only past values)
    for w in ROLL_WINDOWS:
        df[f"rolling_mean_{w}"] = grp["sales"].transform(
            lambda s: s.shift(1).rolling(window=w, min_periods=1).mean()
        ).astype("float32")
        df[f"rolling_std_{w}"] = grp["sales"].transform(
            lambda s: s.shift(1).rolling(window=w, min_periods=1).std()
        ).fillna(0.0).astype("float32")

    return df

# ---- Data IO -----------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    log("Loading data...")
    df = pd.read_csv(path)
    # normalize schema
    needed = {"date", "store", "item", "sales"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    df["date"] = pd.to_datetime(df["date"], utc=False)
    # ensure dtypes
    df["store"] = df["store"].astype("int16")
    df["item"] = df["item"].astype("int16")
    df["sales"] = df["sales"].astype("float32")

    # quick dataset summary
    log_kv("Rows", len(df))
    log_kv("Date range", f"{df['date'].min().date()} → {df['date'].max().date()}")
    log_kv("Stores", df["store"].nunique())
    log_kv("Items", df["item"].nunique())
    return df

# ---- Modeling ----------------------------------------------------------------
@dataclass
class ModelBundle:
    model: RandomForestRegressor
    feature_cols: List[str]

def make_feature_target(df_feat: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    exclude = {"date", "sales"}
    feature_cols = [c for c in df_feat.columns if c not in exclude]
    X = df_feat[feature_cols]
    y = df_feat["sales"]
    return X, y, feature_cols

def time_aware_train_eval(df: pd.DataFrame) -> ModelBundle:
    """
    Fits a RandomForest with a time-aware split (recent tail as validation).
    Adds detailed progress logs.
    """
    log("Building features...")
    df_feat = create_features(df)
    log_kv("Feature columns (pre-drop)", len(df_feat.columns))

    # Drop early rows that lack max lag history to avoid NaNs
    min_lag = max(LAGS) if LAGS else 0
    if min_lag > 0:
        log_kv("Max lag", min_lag)
        df_feat = (
            df_feat.sort_values(["store", "item", "date"])
                  .groupby(["store", "item"], observed=True)
                  .apply(lambda g: g.iloc[min_lag:], include_groups=False)
                  .reset_index(drop=True)
        )

    # Still drop any remaining NaNs (e.g., from first shift of rolling_std)
    before_drop = len(df_feat)
    df_feat = df_feat.dropna()
    log_kv("Dropped NaN rows", before_drop - len(df_feat))
    log_kv("Rows (modeling)", len(df_feat))

    X, y, feature_cols = make_feature_target(df_feat)
    log_kv("Feature columns (final)", len(feature_cols))

    # Time-based split: use 80% oldest for train, newest 20% for validation
    cutoff = df_feat["date"].quantile(0.80)
    train_mask = df_feat["date"] <= cutoff
    val_mask = ~train_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    log_kv("Train rows", len(X_train))
    log_kv("Val rows", len(X_val))
    log_kv("Train date range", f"{df_feat.loc[train_mask, 'date'].min().date()} → {df_feat.loc[train_mask, 'date'].max().date()}")
    log_kv("Val date range", f"{df_feat.loc[val_mask, 'date'].min().date()} → {df_feat.loc[val_mask, 'date'].max().date()}")

    log("Training RandomForestRegressor...")
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    log("Training complete.")

    log("Evaluating on validation set...")
    preds = model.predict(X_val)
    rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
    mae = float(mean_absolute_error(y_val, preds))
    log_kv("Validation RMSE", f"{rmse:.3f}")
    log_kv("Validation MAE", f"{mae:.3f}")

    # Feature importance (top 10)
    imp = (
        pd.DataFrame({"feature": feature_cols, "importance": model.feature_importances_})
          .sort_values("importance", ascending=False)
          .head(10)
    )
    log("[Top features]")
    for _, r in imp.iterrows():
        log(f"  - {r['feature']}: {float(r['importance']):.4f}")

    return ModelBundle(model=model, feature_cols=feature_cols)

def iterative_forecast(df_hist: pd.DataFrame, bundle: ModelBundle, periods: int = 90) -> pd.DataFrame:
    """
    Iteratively forecasts for each future day using the model and
    regenerated features (lags/rollings) per (store, item).
    Shows a *global* tqdm that advances every prediction step.
    """
    out_rows: List[Dict[str, Any]] = []
    stores = df_hist["store"].unique()
    items = df_hist["item"].unique()

    total_steps = int(len(stores) * len(items) * periods)
    log_kv("Forecast horizon (days)", periods)
    log_kv("Stores to forecast", len(stores))
    log_kv("Items per store", len(items))

    # A single progress bar that moves for every prediction
    with tqdm(total=total_steps, desc="Forecasting", unit="step", dynamic_ncols=True) as pbar:
        for s in stores:
            for it in items:
                hist = df_hist[(df_hist["store"] == s) & (df_hist["item"] == it)].copy()
                hist = hist.sort_values("date")
                if hist.empty:
                    # nothing to do for this (store,item)
                    continue

                last_date = hist["date"].max()

                # cache dtypes once
                sales_dtype = hist["sales"].dtype
                store_dtype = hist["store"].dtype
                item_dtype  = hist["item"].dtype
                date_dtype  = hist["date"].dtype

                for step in range(periods):
                    future_date = last_date + pd.Timedelta(days=step + 1)

                    # one-row typed stub to avoid FutureWarning
                    future_stub = pd.DataFrame({
                        "date":  pd.Series([future_date], dtype=date_dtype),
                        "store": pd.Series([s], dtype=store_dtype),
                        "item":  pd.Series([it], dtype=item_dtype),
                        "sales": pd.Series([np.nan], dtype=sales_dtype),
                    })

                    tmp = pd.concat([hist, future_stub], ignore_index=True)
                    tmp_feat = create_features(tmp)

                    feat_row = tmp_feat.iloc[[-1]][bundle.feature_cols]
                    pred = float(bundle.model.predict(feat_row)[0])

                    # append prediction back into history for next step
                    hist = pd.concat(
                        [hist,
                         pd.DataFrame({
                             "date":  [future_date],
                             "store": [s],
                             "item":  [it],
                             "sales": [pred],
                         }).astype({
                             "date": date_dtype,
                             "store": store_dtype,
                             "item": item_dtype,
                             "sales": sales_dtype,
                         })],
                        ignore_index=True,
                    )

                    out_rows.append({
                        "date": future_date,
                        "store": int(s),
                        "item": int(it),
                        "forecast": float(pred),
                    })

                    pbar.update(1)  # <- move the bar every prediction

    fcst = pd.DataFrame(out_rows).sort_values(["store", "item", "date"]).reset_index(drop=True)
    log("Forecasting complete.")
    return fcst


# ---- Plotting util -----------------------------------------------------------
def save_forecast_plot(history: pd.DataFrame, forecast: pd.DataFrame,
                       store: int, item: int, out_path: str,
                       history_days: int = 180):
    """
    Saves a PNG chart with recent history (last history_days) and the forecast line.
    """
    sub_hist = history[(history["store"] == store) & (history["item"] == item)].copy()
    sub_fcst = forecast[(forecast["store"] == store) & (forecast["item"] == item)].copy()
    if sub_hist.empty and sub_fcst.empty:
        log("Nothing to plot for the given store/item.")
        return

    sub_hist = sub_hist.sort_values("date")
    if history_days is not None and len(sub_hist) > 0:
        cutoff_date = sub_hist["date"].max() - pd.Timedelta(days=int(history_days))
        sub_hist = sub_hist[sub_hist["date"] >= cutoff_date]

    plt.figure(figsize=(10, 5))
    if not sub_hist.empty:
        plt.plot(sub_hist["date"], sub_hist["sales"], label="History")
    if not sub_fcst.empty:
        plt.plot(sub_fcst["date"], sub_fcst["forecast"], label="Forecast")

    plt.title(f"Store {store} · Item {item} — History + Forecast")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    log_kv("Saved plot", out_path)

# ---- Public API (Python) -----------------------------------------------------
class DemandForecaster:
    def __init__(self):
        self.bundle: Optional[ModelBundle] = None

    def train(self, df: pd.DataFrame):
        self.bundle = time_aware_train_eval(df)
        return self

    def forecast(self, df_hist: pd.DataFrame, periods: int = 90) -> pd.DataFrame:
        if self.bundle is None:
            raise RuntimeError("Model not trained. Call train() or load a saved model first.")
        return iterative_forecast(df_hist, self.bundle, periods=periods)

    def save(self, path: str = "forecaster.pkl"):
        if self.bundle is None:
            raise RuntimeError("Nothing to save. Train first.")
        joblib.dump(self.bundle, path)
        log_kv("Model saved", path)

    def load(self, path: str = "forecaster.pkl"):
        self.bundle = joblib.load(path)
        log_kv("Model loaded", path)
        return self

# ---- CLI ---------------------------------------------------------------------
def cli_train(data_path: str, model_path: str = "forecaster.pkl"):
    df = load_data(data_path)
    forecaster = DemandForecaster().train(df)
    forecaster.save(model_path)

def cli_forecast(data_path: str, model_path: str, periods: int,
                 out_csv: Optional[str],
                 plot_store: Optional[int], plot_item: Optional[int],
                 plot_out: Optional[str], history_days: int):
    df = load_data(data_path)
    forecaster = DemandForecaster()
    if os.path.exists(model_path):
        forecaster.load(model_path)
    else:
        log(f"Model file '{model_path}' not found. Training now...")
        forecaster.train(df).save(model_path)

    fcst = forecaster.forecast(df, periods=periods)
    if out_csv:
        fcst.to_csv(out_csv, index=False)
        log_kv("Forecast CSV", out_csv)
    else:
        # print first few as a sanity check
        print(fcst.head(20).to_string(index=False))

    # Save plot if requested
    if plot_store is not None and plot_item is not None and plot_out:
        save_forecast_plot(df, fcst, store=int(plot_store), item=int(plot_item),
                           out_path=plot_out, history_days=int(history_days))

# ---- FastAPI (optional) ------------------------------------------------------
if FASTAPI_OK:
    app = FastAPI(title="Nyxion Labs — Demand Forecasting")
    _FORECASTER = DemandForecaster()
    _DATA_DF: Optional[pd.DataFrame] = None

    class TrainBody(BaseModel):
        # [{"date":"2013-01-01","store":1,"item":1,"sales":13}, ...]
        historical_sales: List[Dict[str, Any]]

    class ForecastBody(BaseModel):
        periods: int = 90
        historical_sales: Optional[List[Dict[str, Any]]] = None
        plot_store: Optional[int] = None
        plot_item: Optional[int] = None

    @app.post("/api/v1/forecast/train")
    def train_api(body: TrainBody):
        global _DATA_DF
        _DATA_DF = pd.DataFrame(body.historical_sales)
        _DATA_DF["date"] = pd.to_datetime(_DATA_DF["date"])
        _DATA_DF["store"] = _DATA_DF["store"].astype("int16")
        _DATA_DF["item"] = _DATA_DF["item"].astype("int16")
        _DATA_DF["sales"] = _DATA_DF["sales"].astype("float32")
        _FORECASTER.train(_DATA_DF)
        return {"status": "ok"}

    @app.post("/api/v1/forecast")
    def forecast_api(body: ForecastBody):
        global _DATA_DF
        if body.historical_sales is not None:
            df_hist = pd.DataFrame(body.historical_sales)
            df_hist["date"] = pd.to_datetime(df_hist["date"])
            df_hist["store"] = df_hist["store"].astype("int16")
            df_hist["item"] = df_hist["item"].astype("int16")
            df_hist["sales"] = df_hist["sales"].astype("float32")
        else:
            if _DATA_DF is None:
                return {"error": "No historical data. Call /api/v1/forecast/train first or send historical_sales."}
            df_hist = _DATA_DF

        if _FORECASTER.bundle is None:
            _FORECASTER.train(df_hist)

        fcst = _FORECASTER.forecast(df_hist, periods=int(body.periods))

        # Optional: if plot_store/item provided, save plot to a temporary PNG and return the path
        result = {"forecasts": to_py(fcst.to_dict("records"))}
        if body.plot_store is not None and body.plot_item is not None:
            out_path = f"forecast_store{int(body.plot_store)}_item{int(body.plot_item)}.png"
            save_forecast_plot(df_hist, fcst, store=int(body.plot_store), item=int(body.plot_item),
                               out_path=out_path, history_days=180)
            result["plot_path"] = out_path
        return result

# ---- main --------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Stores × Items Demand Forecasting (with training updates & plot saving)")
    p.add_argument("--data", type=str, help="Path to CSV with columns: date, store, item, sales")
    p.add_argument("--train", action="store_true", help="Train + evaluate model")
    p.add_argument("--model", type=str, default="forecaster.pkl", help="Path to save/load model")
    p.add_argument("--forecast", type=int, help="Forecast N future days (requires --data)")
    p.add_argument("--out", type=str, help="CSV path to save forecasts")
    p.add_argument("--plot-store", type=int, help="Store id to plot")
    p.add_argument("--plot-item", type=int, help="Item id to plot")
    p.add_argument("--plot-out", type=str, help="Path to save PNG forecast plot")
    p.add_argument("--history-days", type=int, default=180, help="Days of history to show on the plot")
    p.add_argument("--serve", action="store_true", help="Run FastAPI server on :8000")
    return p.parse_args()

def main():
    args = parse_args()

    if args.serve:
        if not FASTAPI_OK:
            print("FastAPI not installed. pip install fastapi uvicorn pydantic")
            return
        uvicorn.run("forecast_demo:app", host="0.0.0.0", port=8000, reload=False)
        return

    if not args.data:
        print(__doc__)
        return

    if args.train:
        cli_train(args.data, args.model)

    if args.forecast is not None:
        cli_forecast(args.data, args.model, args.forecast, args.out,
                     args.plot_store, args.plot_item, args.plot_out, args.history_days)

if __name__ == "__main__":
    main()
