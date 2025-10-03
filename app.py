# Nyxion Labs — Demand Forecasting (no .pkl)
# Gradio app that trains on your uploaded CSV, streams updates, and saves outputs.

import os
import io
import json
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ------------------------- Feature engineering -------------------------

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mirrors a common Kaggle-style setup. If your dataset differs, adjust here.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dayofweek"]  = df["date"].dt.dayofweek
    df["quarter"]    = df["date"].dt.quarter
    df["month"]      = df["date"].dt.month
    df["year"]       = df["date"].dt.year
    df["dayofyear"]  = df["date"].dt.dayofyear
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    # Lags (adjust if needed)
    for lag in [7, 14, 30, 90]:
        df[f"sales_lag_{lag}"] = df.groupby(["store", "item"])["sales"].shift(lag)

    # Rolling stats
    for w in [7, 30]:
        grp = df.groupby(["store", "item"])["sales"]
        df[f"sales_rm_{w}"]  = grp.transform(lambda x: x.rolling(window=w, min_periods=1).mean())
        df[f"sales_rstd_{w}"] = grp.transform(lambda x: x.rolling(window=w, min_periods=2).std())

    # After lagging, initial rows will have NaNs — we drop them for training
    return df

def feature_columns(df: pd.DataFrame) -> List[str]:
    exclude = {"date", "sales", "store", "item"}
    return [c for c in df.columns if c not in exclude]

def list_pairs(df: pd.DataFrame) -> List[str]:
    pairs = df[["store", "item"]].drop_duplicates().sort_values(["store", "item"]).values.tolist()
    return [f"{int(s)} / {int(i)}" for s, i in pairs]

# ------------------------- Training & Forecast -------------------------

def train_model(df: pd.DataFrame, progress: gr.Progress) -> Tuple[RandomForestRegressor, dict, List[str]]:
    """
    Trains a RandomForest on engineered features. Streams simple progress updates.
    Returns model, metrics, and the feature column order used.
    """
    progress(0.05, desc="Engineering features…")
    df_fe = create_features(df)
    # Drop rows with NaN from lags for training
    df_train = df_fe.dropna().copy()
    if df_train.empty:
        raise gr.Error("After feature engineering, no rows left to train (too few historical rows). Upload more history.")

    feats = feature_columns(df_train)
    X = df_train[feats]
    y = df_train["sales"]

    progress(0.20, desc="Splitting train/validation…")
    Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.2, random_state=42)

    progress(0.35, desc="Training RandomForest (120 trees)…")
    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_split=8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(Xtr, ytr)

    progress(0.75, desc="Evaluating…")
    pred = model.predict(Xv)
    rmse = float(np.sqrt(mean_squared_error(yv, pred)))
    mae  = float(mean_absolute_error(yv, pred))

    # Basic feature importances
    imp = sorted(zip(feats, model.feature_importances_), key=lambda t: t[1], reverse=True)[:10]
    metrics = {
        "rows_train": int(len(df_train)),
        "rmse": rmse,
        "mae": mae,
        "top_features": [{"feature": f, "importance": round(v, 5)} for f, v in imp]
    }

    progress(0.9, desc="Model ready")
    return model, metrics, feats

def _finalize_single_row(feat_row: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaNs caused by lags/rolling for a single-step forecast row.
    Uses robust defaults to avoid crashes and over-strictness.
    """
    fr = feat_row.copy()

    # Prefer recent rolling means as proxy for missing lags
    for c in list(fr.columns):
        if c.startswith("sales_lag_") and pd.isna(fr.iloc[0][c]):
            proxy = None
            for p in ("sales_rm_7", "sales_rm_30"):
                if p in fr.columns and not pd.isna(fr.iloc[0][p]):
                    proxy = float(fr.iloc[0][p]); break
            fr.loc[fr.index, c] = 0.0 if proxy is None else proxy

    # Rolling std NaNs → 0
    for c in list(fr.columns):
        if c.startswith("sales_rstd_") and pd.isna(fr.iloc[0][c]):
            fr.loc[fr.index, c] = 0.0

    # Any remaining NaNs → 0
    fr = fr.fillna(0.0)
    return fr

def iterative_forecast(model: RandomForestRegressor,
                       full_df: pd.DataFrame,
                       feats: List[str],
                       store: int,
                       item: int,
                       periods: int,
                       progress: gr.Progress) -> Tuple[pd.DataFrame, str]:
    """
    Auto-regressive N-day forecast for a single (store,item).
    Saves a plot and returns (forecast_df, plot_path).
    """
    hist = full_df[(full_df["store"] == store) & (full_df["item"] == item)].copy()
    if hist.empty:
        raise gr.Error(f"No rows for store={store}, item={item} in the uploaded CSV.")
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.sort_values("date").reset_index(drop=True)

    last_date = hist["date"].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                                 periods=int(periods), freq="D")

    # Work dataframe with just this pair; we append predictions so lags update.
    work = hist[["date", "store", "item", "sales"]].copy()

    preds = []
    for t, d in enumerate(future_dates, start=1):
        progress(0.90 + 0.10 * (t / periods), desc=f"Forecasting day {t}/{periods}")

        # Seed stub sales with last known (prevents all-NA concat warning)
        seed = float(work["sales"].iloc[-1]) if not work["sales"].empty else 0.0
        stub = pd.DataFrame({"date": [d], "store": [store], "item": [item], "sales": [seed]})

        tmp = pd.concat([work, stub], ignore_index=True)
        feat_last = create_features(tmp).iloc[-1:]  # last row
        feat_last = _finalize_single_row(feat_last)

        # Align columns for model
        missing = [c for c in feats if c not in feat_last.columns]
        for m in missing:
            feat_last[m] = 0.0
        feat_last = feat_last[feats]

        yhat = float(model.predict(feat_last)[0])

        # Append prediction so future lags use it
        stub.loc[0, "sales"] = yhat
        work = pd.concat([work, stub], ignore_index=True)

        preds.append({"date": d, "store": store, "item": item, "forecast": yhat})

    fdf = pd.DataFrame(preds)

    # -------- Plot & save --------
    os.makedirs("runs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    show_hist = work.iloc[:-periods].tail(200)  # last 200 historical points
    ax.plot(show_hist["date"], show_hist["sales"], label="History")
    ax.plot(fdf["date"], fdf["forecast"], label="Forecast")
    ax.set_title(f"Store {store} / Item {item} — {periods}-day Forecast")
    ax.set_xlabel("Date"); ax.set_ylabel("Sales"); ax.legend()
    fig.tight_layout()
    plot_path = os.path.join("runs", "forecast_plot.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return fdf, plot_path

# ------------------------- Gradio UI -------------------------

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## Nyxion Labs · Demand Forecasting (train-on-upload, no .pkl)")

    ds_state = gr.State(value=None)      # raw dataframe
    feats_state = gr.State(value=None)   # feature names used by model
    model_state = gr.State(value=None)   # trained model

    with gr.Row():
        file_in = gr.File(file_types=[".csv"], label="Upload train.csv (columns: date,store,item,sales)")
        pair_dd = gr.Dropdown(choices=[], label="Store / Item", value=None, interactive=True)
        horizon = gr.Slider(7, 180, value=90, step=1, label="Forecast horizon (days)")

    with gr.Row():
        train_btn = gr.Button("Train Model", variant="primary")
        forecast_btn = gr.Button("Forecast Selected Pair")
        reset_btn = gr.Button("Reset")

    with gr.Row():
        metrics_json = gr.JSON(label="Training metrics")
    with gr.Row():
        plot_img = gr.Image(type="filepath", label="History + Forecast (saved to runs/forecast_plot.png)")
    with gr.Row():
        csv_out = gr.File(label="Download forecasts.csv")

    # ---------- Callbacks ----------

    def on_file_loaded(file_obj):
        if file_obj is None:
            return None, gr.update(choices=[], value=None), "Please upload a CSV."

        try:
            df = pd.read_csv(file_obj.name)
        except Exception as e:
            raise gr.Error(f"Failed to read CSV: {e}")

        req = {"date", "store", "item", "sales"}
        if not req.issubset(df.columns):
            raise gr.Error(f"CSV must contain columns: {', '.join(sorted(req))}")

        # Basic normalization
        df["date"] = pd.to_datetime(df["date"])
        try:
            df["store"] = df["store"].astype(int)
            df["item"]  = df["item"].astype(int)
        except Exception:
            pass

        pairs = list_pairs(df)
        default = pairs[0] if pairs else None
        summary = f"Loaded {len(df):,} rows; {len(pairs)} (store,item) pairs."
        return df, gr.update(choices=pairs, value=default), summary

    file_in.change(on_file_loaded, inputs=[file_in], outputs=[ds_state, pair_dd, metrics_json])

    def on_train(df_cached, progress=gr.Progress()):
        if df_cached is None:
            raise gr.Error("Upload a CSV first.")
        model, metrics, feats = train_model(df_cached, progress)
        return model, feats, metrics

    train_btn.click(on_train, inputs=[ds_state], outputs=[model_state, feats_state, metrics_json])

    def on_forecast(df_cached, model, feats, pair_str, horizon_days, progress=gr.Progress()):
        if df_cached is None:
            raise gr.Error("Upload a CSV first.")
        if model is None or feats is None:
            raise gr.Error("Train the model first.")
        if not pair_str:
            raise gr.Error("Select a store/item pair.")
        try:
            store, item = [int(x.strip()) for x in pair_str.split("/")[:2]]
        except Exception:
            raise gr.Error("Invalid pair format. Expected like '1 / 1'.")

        fdf, plot_path = iterative_forecast(model, df_cached, feats, store, item, int(horizon_days), progress)
        os.makedirs("runs", exist_ok=True)
        csv_path = os.path.join("runs", "forecasts.csv")
        fdf.to_csv(csv_path, index=False)

        summary = {
            "store": store,
            "item": item,
            "horizon_days": int(horizon_days),
            "n_points": int(len(fdf)),
            "forecast_start": str(fdf["date"].min()),
            "forecast_end": str(fdf["date"].max())
        }
        return summary, plot_path, csv_path

    forecast_btn.click(
        on_forecast,
        inputs=[ds_state, model_state, feats_state, pair_dd, horizon],
        outputs=[metrics_json, plot_img, csv_out]
    )

    def on_reset():
        # Clear everything
        return None, gr.update(choices=[], value=None), 90, None, None, None, None

    reset_btn.click(on_reset, outputs=[file_in, pair_dd, horizon, ds_state, model_state, feats_state, metrics_json])

if __name__ == "__main__":
    demo.launch()
