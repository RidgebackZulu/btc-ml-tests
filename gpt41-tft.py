import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import torch
from pytorch_lightning import Trainer
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, Baseline, QuantileLoss
from pytorch_forecasting.data import NaNLabelEncoder

from sklearn.preprocessing import StandardScaler

import streamlit as st
import plotly.graph_objs as go

# ----------------- Data Fetching -----------------
@st.cache_data
def fetch_data(days=365):
    end = datetime.today()
    start = end - timedelta(days=days + 90)  # get extra days for context
    btc = yf.download('BTC-USD', start=start, end=end)
    btc = btc[['Close']].reset_index()  # reset index to get 'Date' column

    # Flatten columns if multiindex
    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = ['_'.join([c for c in col if c]).strip() for col in btc.columns.values]

    # Now ensure a column called 'date'
    if 'Date' in btc.columns:
        btc.rename(columns={'Date': 'date'}, inplace=True)
    # In case some future yfinance change already makes it 'date'
    # or flattening process left it that way
    # filter down to only 'date' and 'Close'
    btc.rename(columns={'Close': 'price'}, inplace=True)

    btc['date'] = pd.to_datetime(btc['date'])  # this line is now completely safe

    btc['time_idx'] = np.arange(len(btc))
    btc['group'] = 0  # for PyTorch Forecasting
    return btc

# ----------------- Preprocessing -----------------
def preprocess_btc(df, pred_len=90):
    scaler = StandardScaler()
    df['price_scaled'] = scaler.fit_transform(df[['price']])

    last_train_idx = len(df) - pred_len
    train_df = df.iloc[:last_train_idx].copy()
    valid_df = df.iloc[last_train_idx:].copy()
    return train_df, valid_df, scaler

# ----------------- TFT & Dataset Setup -----------------
def setup_dataset(df, pred_len=90, max_encoder_length=30):
    max_prediction_length = pred_len  # days to predict
    training_cutoff = df['time_idx'].max() - pred_len

    dataset = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="price_scaled",
        group_ids=["group"],
        min_encoder_length=max_encoder_length,
        max_encoder_length=max_encoder_length,
        min_prediction_length=pred_len,
        max_prediction_length=pred_len,
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["price_scaled"],
        target_normalizer=NaNLabelEncoder(),
    )
    return dataset

# ----------------- TFT Training -----------------
def train_tft(train_dataset, val_dataset, max_epochs=10):
    batch_size = 32
    train_dataloader = train_dataset.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = val_dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        train_dataset,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.1,
        hidden_continuous_size=8,
        output_size=7,
        loss=QuantileLoss(),
        log_interval=1,
        reduce_on_plateau_patience=4,
    )

    trainer = Trainer(
        max_epochs=max_epochs,
        enable_checkpointing=False,
        logger=False,
        enable_model_summary=False,
        accelerator="auto"
    )

    trainer.fit(
        tft,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )

    return tft

# ----------------- Prediction -----------------
def make_predictions(tft, dataset, raw_df, pred_len, scaler):
    # Predict last pred_len (e.g., 90) days
    future_df = raw_df.copy()
    # To predict future, append rows with fake data for time_idx/prediction range
    last_time_idx = raw_df['time_idx'].max()
    future_dates = [raw_df['date'].max() + timedelta(days=i+1) for i in range(pred_len)]
    pred_data = pd.DataFrame({
        'date': future_dates,
        'price': np.nan,
        'time_idx': np.arange(last_time_idx + 1, last_time_idx + pred_len + 1),
        'group': 0,
        'price_scaled': 0
    })
    future_df = pd.concat([future_df, pred_data], ignore_index=True)

    # Dataset for prediction
    predict_dataset = setup_dataset(future_df, pred_len=pred_len, max_encoder_length=30)
    predict_loader = predict_dataset.to_dataloader(train=False, batch_size=1, num_workers=0)

    raw_predictions, x = tft.predict(predict_loader, mode="raw", return_x=True)
    # Attention: The prediction indexes might not be exact, get the last prediction seq.
    preds = raw_predictions["prediction"].detach().numpy().squeeze()
    # shape: (batch, prediction_length, quantiles)
    # We'll use 0.5 quantile (median)
    median_preds = preds[..., 2]  # 0:0.1, 1:0.5, 2:0.9

    # Inverse transform
    median_preds = scaler.inverse_transform(median_preds.reshape(-1,1)).flatten()

    return median_preds

# ----------------- Streamlit App -----------------
def app():
    st.title('Bitcoin Price Forecast with Temporal Fusion Transformer')
    st.write("""
    This app forecasts Bitcoin's price for the next 30, 60, and 90 days using the Temporal Fusion Transformer model.
    """)

    df = fetch_data()
    st.write("Latest Data:", df.tail())

    train_df, valid_df, scaler = preprocess_btc(df)

    pred_len = 90
    dataset = setup_dataset(train_df, pred_len=pred_len)
    val_dataset = setup_dataset(df, pred_len=pred_len)

    with st.spinner('Training Temporal Fusion Transformer, please wait (about 1-2 minutes)...'):
        tft = train_tft(dataset, val_dataset, max_epochs=10)

    st.write("Model trained.")
    with st.spinner('Making predictions...'):
        preds_90 = make_predictions(tft, dataset, df, pred_len=90, scaler=scaler)
        preds_30 = preds_90[:30]
        preds_60 = preds_90[:60]

    # Prepare plot data
    past_data = df.copy()
    future_dates = [past_data['date'].iloc[-1] + timedelta(days=i+1) for i in range(90)]
    forecast_30 = pd.DataFrame({'date': future_dates[:30], 'forecast': preds_30})
    forecast_60 = pd.DataFrame({'date': future_dates[:60], 'forecast': preds_60})
    forecast_90 = pd.DataFrame({'date': future_dates[:90], 'forecast': preds_90})

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=past_data['date'], y=past_data['price'],
                             mode='lines', name='Historical Price'))
    fig.add_trace(go.Scatter(x=forecast_30['date'], y=forecast_30['forecast'],
                             mode='lines+markers', name='Forecast 30d'))
    fig.add_trace(go.Scatter(x=forecast_60['date'], y=forecast_60['forecast'],
                             mode='lines+markers', name='Forecast 60d', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=forecast_90['date'], y=forecast_90['forecast'],
                             mode='lines+markers', name='Forecast 90d', line=dict(dash='dot')))

    fig.update_layout(title='Bitcoin Price Forecast', xaxis_title='Date', yaxis_title='Price (USD)', legend_title="Legend", hovermode="x unified")

    st.plotly_chart(fig, use_container_width=True)

    st.write("Forecast values for next 90 days:", forecast_90)

if __name__ == '__main__':
    app()