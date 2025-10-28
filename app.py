import os
import time
import random
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend
import matplotlib.pyplot as plt
import yfinance as yf
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from flask import Flask, render_template, request, flash

# ------------------ Setup ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-key")
os.makedirs("static/plots", exist_ok=True)

# Ensure templates and static files refresh during development
app.config['TEMPLATES_AUTO_RELOAD'] = True
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.jinja_env.auto_reload = True
app.jinja_env.cache = {}

# Cache-busting for static assets and no-cache headers in dev
BUILD_VERSION = os.environ.get("BUILD_VERSION", str(int(time.time())))

@app.context_processor
def inject_globals():
    return {"ASSET_VERSION": BUILD_VERSION}

@app.after_request
def add_no_cache_headers(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp

# ------------------ Models ------------------
class StockLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)

class StockGRU(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.gru(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)

# ------------------ Indicators ------------------
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def add_indicators(df):
    df["Rsi"] = compute_rsi(df["Close"], 14)
    df["Sma_20"] = df["Close"].rolling(20).mean()
    df["Ema_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["Support"] = df["Low"].rolling(20).min()
    df["Resistance"] = df["High"].rolling(20).max()
    return df.dropna()

# ------------------ Sequences ------------------
def create_sequences(data, window):
    X, y = [], []
    for i in range(len(data)-window):
        X.append(data[i:i+window])
        y.append(data[i+window][0])
    return np.array(X), np.array(y)

# ------------------ Training ------------------
def set_seeds(seed: int = 42):
    """Set seeds across libraries for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may have perf impact)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(model, train_loader, X_val, y_val, epochs=60, patience=10):
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    best_loss = float("inf")
    counter = 0
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output = model(X_batch).squeeze()
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val).squeeze()
            val_loss = criterion(val_pred, y_val).item()
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    return model

# ------------------ Forecast ------------------
def _latest_indicators_from_close(close_series: pd.Series) -> dict:
    """Compute indicators using only the Close series; proxy Support/Resistance via Close min/max."""
    # Coerce input to a 1D pandas Series
    if isinstance(close_series, (int, float, np.integer, np.floating)):
        close_series = pd.Series([float(close_series)])
    elif isinstance(close_series, np.ndarray):
        arr = np.asarray(close_series)
        if arr.ndim > 1:
            arr = arr.reshape(-1)  # flatten any 2D input
        close_series = pd.Series(arr)
    elif isinstance(close_series, pd.DataFrame):
        # Use the first column if a DataFrame is passed by mistake
        close_series = close_series.iloc[:, 0]
    elif not isinstance(close_series, pd.Series):
        # Fallback: try to construct a Series; if nested, flatten
        try:
            arr = np.asarray(close_series)
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            close_series = pd.Series(arr)
        except Exception:
            close_series = pd.Series(list(close_series))

    # Ensure numeric dtype
    close_series = pd.to_numeric(close_series, errors='coerce')
    close_series = close_series.dropna()

    df_tmp = pd.DataFrame({"Close": close_series})
    df_tmp["Rsi"] = compute_rsi(df_tmp["Close"], 14)
    df_tmp["Sma_20"] = df_tmp["Close"].rolling(20).mean()
    df_tmp["Ema_20"] = df_tmp["Close"].ewm(span=20, adjust=False).mean()
    df_tmp["Support"] = df_tmp["Close"].rolling(20).min()
    df_tmp["Resistance"] = df_tmp["Close"].rolling(20).max()
    df_tmp.fillna(method="ffill", inplace=True)
    for col in ["Rsi", "Sma_20", "Ema_20", "Support", "Resistance"]:
        df_tmp[col].fillna(df_tmp["Close"], inplace=True)
    latest = df_tmp.iloc[-1]
    return {
        "Close": float(latest["Close"]),
        "Rsi": float(latest["Rsi"]),
        "Sma_20": float(latest["Sma_20"]),
        "Ema_20": float(latest["Ema_20"]),
        "Support": float(latest["Support"]),
        "Resistance": float(latest["Resistance"]),
    }


def forecast_future(
    model,
    initial_scaled_seq: np.ndarray,
    initial_close_series: pd.Series,
    scalers: dict,
    features: list,
    window_size=30,
    days=30,
    damping_alpha: float = 0.3,
    max_pct_change: float = 0.03,
    blend_with_ma: bool = True,
    blend_weight: float = 0.6,
    ma_span: int = 10,
    clamp_sr: bool = True,
    sr_margin: float = 0.02,
    clamp_bb: bool = True,
    bb_window: int = 20,
    bb_k: float = 2.0,
    ret_bias: float = 0.0,
    ret_scale: float = 1.0,
):
    """
    Iteratively predict 'days' into the future with dynamic feature recomputation.
    - Model outputs scaled Close; we inverse-transform to raw close for plotting and feature updates.
    - At each step, recompute indicators from the Close series and scale them with train-fitted scalers.
    """
    model.eval()
    preds_raw = []
    seq_scaled = initial_scaled_seq.copy()
    # Force close series to be a 1D float Series
    try:
        close_series = pd.Series(np.asarray(initial_close_series).reshape(-1)).astype(float)
    except Exception:
        close_series = pd.Series(list(initial_close_series)).astype(float)

    with torch.no_grad():
        for _ in range(days):
            X = torch.tensor(seq_scaled[-window_size:], dtype=torch.float32).unsqueeze(0).to(device)
            # Model predicts next-step log return
            pred_ret = float(np.atleast_1d(model(X).squeeze().cpu().numpy())[0])
            # Calibrate to recent error/bias and scale
            if not np.isfinite(ret_scale) or ret_scale <= 0:
                ret_scale = 1.0
            pred_ret = (pred_ret - float(ret_bias)) / float(ret_scale)
            # Dampen returns towards zero to reduce volatility
            pred_ret = damping_alpha * pred_ret
            # Cap per-step return magnitude
            pred_ret = float(np.clip(pred_ret, -max_pct_change, max_pct_change))

            last_close = float(close_series.iloc[-1])
            # Compute bands from current history BEFORE adding next point
            latest_feats_before = _latest_indicators_from_close(close_series)
            sr_low = float(latest_feats_before["Support"]) * (1.0 - sr_margin)
            sr_high = float(latest_feats_before["Resistance"]) * (1.0 + sr_margin)
            if clamp_bb:
                ma = float(close_series.rolling(bb_window, min_periods=1).mean().iloc[-1])
                std = float(close_series.rolling(bb_window, min_periods=1).std().iloc[-1]) if len(close_series) > 1 else 0.0
                bb_low = ma - bb_k * (0.0 if np.isnan(std) else std)
                bb_high = ma + bb_k * (0.0 if np.isnan(std) else std)
            else:
                bb_low = -np.inf
                bb_high = np.inf

            next_close_model = last_close * np.exp(pred_ret)

            # Moving average baseline blend for stability
            if blend_with_ma:
                baseline_ma = close_series.ewm(span=ma_span, adjust=False).mean().iloc[-1]
                next_close = blend_weight * next_close_model + (1.0 - blend_weight) * float(baseline_ma)
            else:
                next_close = next_close_model

            # Clamp to bands for realism
            if clamp_sr or clamp_bb:
                low_band = max(sr_low if clamp_sr else -np.inf, bb_low)
                high_band = min(sr_high if clamp_sr else np.inf, bb_high)
                if not np.isfinite(low_band) or not np.isfinite(high_band) or low_band >= high_band:
                    # Fallback to a small band around last_close
                    low_band = last_close * 0.97
                    high_band = last_close * 1.03
                next_close = float(np.clip(next_close, low_band, high_band))
            preds_raw.append(next_close)

            # Update raw close series
            close_series = pd.concat([close_series, pd.Series([next_close])], ignore_index=True)
            latest_feats_raw = _latest_indicators_from_close(close_series)

            # Build and scale feature row in the trained feature order
            feat_row_scaled = []
            for feat in features:
                val = np.array([[latest_feats_raw[feat]]], dtype=float)
                scaled_val = scalers[feat].transform(val)[0, 0]
                feat_row_scaled.append(scaled_val)
            feat_row_scaled = np.array(feat_row_scaled, dtype=float)

            # Append new scaled feature row to sequence
            seq_scaled = np.vstack([seq_scaled, feat_row_scaled])

    return np.array(preds_raw)

# ------------------ Pipeline ------------------
def pipeline_and_plot(symbol, start, end, window_size=60, epochs=60, forecast_days=14):
    df = yf.download(symbol, start=start, end=end, auto_adjust=True)
    if df.empty:
        return None, None, "No data returned for the selected symbol/date range. Please adjust and try again."

    required_cols = ['Open','High','Low','Close','Volume']
    df = df[[c for c in required_cols if c in df.columns]].copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(inplace=True)

    df = add_indicators(df)
    # Use only features we can recompute consistently during forecasting
    features = ['Close','Rsi','Sma_20','Ema_20']

    # Compute log returns as the prediction target
    df['LogRet'] = np.log(df['Close']).diff()
    df.dropna(inplace=True)

    # Basic validation: ensure enough rows for windowing and train/test split
    if len(df) < (window_size * 3):
        # Need at least 3x window to have meaningful train/val/test
        return None, None, "Not enough data after indicators/returns. Try a longer date range."

    # Split BEFORE fitting scalers to avoid leakage
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # Fit scalers on TRAIN only, transform both train and test
    scalers = {feat: MinMaxScaler() for feat in features}
    for feat in features:
        train_df[feat] = scalers[feat].fit_transform(train_df[[feat]])
        test_df[feat] = scalers[feat].transform(test_df[[feat]])

    feat_train = train_df[features].values
    feat_test = test_df[features].values
    feat_full = np.vstack([feat_train, feat_test])

    target_full = df['LogRet'].values.astype(float)
    raw_close_full = df['Close'].values.astype(float)

    # Build sequences for train/test using target index to determine split, and keep prev_close for evaluation
    X_train_list, y_train_list = [], []
    X_test_list, y_test_list, prev_close_test_list = [], [], []
    for i in range(len(feat_full) - window_size):
        X_seq = feat_full[i:i+window_size]
        target_idx = i + window_size  # predict next-step return at this index
        y_val = target_full[target_idx]
        if target_idx < split_idx:
            X_train_list.append(X_seq)
            y_train_list.append(y_val)
        else:
            X_test_list.append(X_seq)
            y_test_list.append(y_val)
            prev_close_test_list.append(raw_close_full[target_idx - 1])  # previous close to reconstruct price

    if len(X_train_list) == 0 or len(X_test_list) == 0:
        return None, None, "Not enough sequences after split. Try a longer date range or smaller window."

    X_train = np.asarray(X_train_list, dtype=np.float32)
    y_train = np.asarray(y_train_list, dtype=np.float32)
    X_test = np.asarray(X_test_list, dtype=np.float32)
    y_test = np.asarray(y_test_list, dtype=np.float32)
    prev_close_test = np.asarray(prev_close_test_list, dtype=np.float32).reshape(-1)

    X_train = torch.tensor(X_train,dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train,dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test,dtype=torch.float32).to(device)
    y_test = torch.tensor(y_test,dtype=torch.float32).to(device)

    # Train/validation split from training set for early stopping
    val_split = int(len(X_train) * 0.85)
    X_tr, y_tr = X_train[:val_split], y_train[:val_split]
    X_val, y_val = X_train[val_split:], y_train[val_split:]

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)

    set_seeds(42)
    lstm_model = StockLSTM(len(features)).to(device)
    lstm_model = train_model(lstm_model, train_loader, X_val, y_val, epochs)

    set_seeds(43)
    gru_model = StockGRU(len(features)).to(device)
    gru_model = train_model(gru_model, train_loader, X_val, y_val, epochs)

    lstm_model.eval()
    gru_model.eval()
    with torch.no_grad():
        lstm_ret_pred = np.atleast_1d(lstm_model(X_test).squeeze().cpu().numpy()).astype(float).reshape(-1)
        gru_ret_pred = np.atleast_1d(gru_model(X_test).squeeze().cpu().numpy()).astype(float).reshape(-1)
        true_ret = np.atleast_1d(y_test.squeeze().cpu().numpy() if hasattr(y_test, 'cpu') else y_test.numpy() if hasattr(y_test, 'numpy') else np.asarray(y_test)).astype(float).reshape(-1)

    # Reconstruct prices from returns
    true_price = (prev_close_test.reshape(-1) * np.exp(true_ret.reshape(-1))).reshape(-1)
    lstm_price = (prev_close_test.reshape(-1) * np.exp(lstm_ret_pred.reshape(-1))).reshape(-1)
    gru_price = (prev_close_test.reshape(-1) * np.exp(gru_ret_pred.reshape(-1))).reshape(-1)

    # Report RMSE in price space
    rmse_lstm = float(np.sqrt(mean_squared_error(true_price, lstm_price)))
    rmse_gru = float(np.sqrt(mean_squared_error(true_price, gru_price)))

    # Avoid training and testing RF on the same data; use a holdout within test
    stacked_features = np.column_stack((lstm_price, gru_price))
    if len(stacked_features) > 10:
        holdout = max(10, int(len(stacked_features) * 0.4))
        X_rf_train = stacked_features[:-holdout]
        y_rf_train = true_price[:-holdout]
        X_rf_test = stacked_features[-holdout:]
        y_rf_test = true_price[-holdout:]
        rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
        rf_model.fit(X_rf_train, y_rf_train)
        rf_preds = rf_model.predict(np.vstack([X_rf_train, X_rf_test])).reshape(-1)
        # For plotting continuity; compute RF RMSE on its test region
        rf_rmse = float(np.sqrt(mean_squared_error(y_rf_test, rf_model.predict(X_rf_test))))
    else:
        rf_model = None
        rf_preds = ((lstm_price + gru_price) / 2.0).reshape(-1)
        rf_rmse = None

    # ---- Accuracy metrics (Ensemble over full test window) ----
    y_true_arr = np.asarray(true_price).reshape(-1).astype(float)
    y_pred_arr = np.asarray(rf_preds).reshape(-1).astype(float)
    valid_mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    y_true_safe = y_true_arr[valid_mask]
    y_pred_safe = y_pred_arr[valid_mask]
    if y_true_safe.size:
        eps = 1e-8
        mape_ens = float(np.mean(np.abs((y_true_safe - y_pred_safe) / np.clip(np.abs(y_true_safe), eps, None))) * 100.0)
        r2_ens = float(r2_score(y_true_safe, y_pred_safe))
    else:
        mape_ens, r2_ens = float('nan'), float('nan')

    # -------- Future Forecast --------
    # For future forecast, start from the last known sequence (scaled) and raw close series
    initial_seq = feat_full[-window_size:]
    # Ensure raw close is a flat 1D float Series
    close_col = df['Close']
    if isinstance(close_col, pd.DataFrame):
        # If MultiIndex produced a DataFrame, take the first column
        close_col = close_col.iloc[:, 0]
    raw_close_series = pd.Series(np.asarray(close_col).reshape(-1).astype(float))

    # Calibrate returns using the recent portion of test predictions vs actuals (ensemble bias/scale)
    try:
        pred_ret_avg = (lstm_ret_pred + gru_ret_pred) / 2.0
        cal_w = max(10, int(0.3 * len(true_ret)))
        pred_last = pred_ret_avg[-cal_w:]
        true_last = true_ret[-cal_w:]
        bias = float(np.mean(pred_last - true_last))
        std_pred = float(np.std(pred_last)) + 1e-8
        std_true = float(np.std(true_last)) + 1e-8
        scale = max(std_pred / std_true, 1e-6)
    except Exception:
        bias, scale = 0.0, 1.0

    lstm_future = forecast_future(
        lstm_model,
        initial_seq,
        raw_close_series,
        scalers,
        features,
        window_size,
        forecast_days,
        damping_alpha=0.3,
        max_pct_change=0.03,
        blend_with_ma=True,
        blend_weight=0.6,
        ma_span=10,
        clamp_sr=True,
        sr_margin=0.02,
        clamp_bb=True,
        bb_window=20,
        bb_k=2.0,
        ret_bias=bias,
        ret_scale=scale,
    )
    gru_future = forecast_future(
        gru_model,
        initial_seq,
        raw_close_series,
        scalers,
        features,
        window_size,
        forecast_days,
        damping_alpha=0.3,
        max_pct_change=0.03,
        blend_with_ma=True,
        blend_weight=0.6,
        ma_span=10,
        clamp_sr=True,
        sr_margin=0.02,
        clamp_bb=True,
        bb_window=20,
        bb_k=2.0,
        ret_bias=bias,
        ret_scale=scale,
    )
    future_forecast = (lstm_future + gru_future) / 2

    # -------- Plot --------
    plt.figure(figsize=(14,6))
    plt.plot(np.asarray(true_price).reshape(-1), label=f"Actual (Test)", linewidth=2)
    plt.plot(np.asarray(lstm_price).reshape(-1), label=f"LSTM (RMSE: {rmse_lstm:.2f})", linestyle='--')
    plt.plot(np.asarray(gru_price).reshape(-1), label=f"GRU (RMSE: {rmse_gru:.2f})", linestyle=':')
    if rf_model is not None and rf_rmse is not None:
        plt.plot(np.asarray(rf_preds).reshape(-1), label=f"Random Forest (holdout RMSE: {rf_rmse:.2f})", linestyle='-')
    else:
        plt.plot(np.asarray(rf_preds).reshape(-1), label="Ensemble Avg", linestyle='-')

    # Future forecast line
    forecast_index = np.arange(len(true_price), len(true_price) + forecast_days)
    plt.plot(forecast_index, future_forecast, label=f"{forecast_days}-day Forecast", color="red", linewidth=2)

    plt.title(f"{symbol} Predictions + {forecast_days}-Day Forecast")
    plt.legend()
    plt.grid(True)
    plot_path = f"static/plots/{symbol}_pred.png"
    plt.savefig(plot_path)
    plt.close()

    # Return accuracy metrics for display in UI
    metrics = {"r2": r2_ens, "mape": mape_ens}
    return metrics, plot_path, None

# ------------------ Flask ------------------
@app.route("/", methods=["GET","POST"])
def index():
    metrics = None
    plot_path = None
    error = None
    symbol_val = ""
    start_val = ""
    end_val = ""
    horizon = 14
    if request.method=="POST":
        symbol = (request.form.get("symbol") or "").strip().upper()
        start = request.form.get("start")
        end = request.form.get("end")
        symbol_val, start_val, end_val = symbol, (start or ""), (end or "")
        if not symbol or not start or not end:
            error = "Please enter symbol, start date, and end date."
        else:
            # Horizon from form (optional)
            try:
                horizon = int(request.form.get("horizon") or 14)
            except Exception:
                horizon = 14
            horizon = max(1, min(60, horizon))
            metrics, plot_path, error = pipeline_and_plot(symbol, start, end, forecast_days=horizon)
        if error:
            flash(error, "error")
    return render_template(
        "index.html",
        metrics=metrics,
        plot_path=plot_path,
        symbol=symbol_val,
        start=start_val,
        end=end_val,
        horizon=horizon,
    )

if __name__=="__main__":
    app.run(debug=True)
