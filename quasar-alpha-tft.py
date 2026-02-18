import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
import numpy as np
import torch

import pytorch_lightning as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet, GroupNormalizer, QuantileLoss
import plotly.graph_objs as go
import datetime
import os, webbrowser

# download TWO YEARS (~730 days) of data
btc = yf.download("BTC-USD", period="730d", interval="1d")
if isinstance(btc.columns, pd.MultiIndex):
    btc.columns = btc.columns.get_level_values(0)
    
btc = btc.reset_index()
btc = btc[['Date', 'Close']]   # keep Date and Close price
btc.rename(columns={'Date': 'date', 'Close': 'value'}, inplace=True)

btc['date'] = pd.to_datetime(btc['date'])
btc = btc.sort_values('date').reset_index(drop=True)

# integer time index
btc['time_idx'] = np.arange(len(btc))

# group id, required even if forecasting single time series
btc['series'] = 'BTC'

# params
max_encoder_length = 365
max_prediction_length = 90

# cutoff point for training series (so model sees 365 past and predicts 90 into future)
cutoff = btc['time_idx'].max() - max_prediction_length

training = TimeSeriesDataSet(
    btc[btc['time_idx'] <= cutoff],
    time_idx='time_idx',
    target='value',
    group_ids=['series'],
    max_encoder_length=max_encoder_length,
    max_prediction_length=max_prediction_length,
    time_varying_unknown_reals=['value'],
    target_normalizer=GroupNormalizer(groups=["series"], transformation="softplus")
)

validation = TimeSeriesDataSet.from_dataset(training, btc, predict=True, stop_randomization=True)

train_loader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
val_loader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)

pl.seed_everything(42)
trainer = pl.Trainer(accelerator="cpu", max_epochs=30, devices="auto", enable_model_summary=True, logger=False, enable_checkpointing=False)

tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=16,
    attention_head_size=1,
    dropout=0.1,
    hidden_continuous_size=8,
    loss=QuantileLoss(),
    reduce_on_plateau_patience=4,
    optimizer="adam"
)

trainer.fit(
    tft,
    train_dataloaders=train_loader,
    val_dataloaders=val_loader
)

# generate forecasts (raw outputs to get quantiles)
raw_predictions, x = tft.predict(val_loader, mode="raw", return_x=True)

# Helper function to extract quantile predictions (e.g., median)
def get_quantile_preds(raw_preds, quantile=0.5):
    idx = tft.loss.quantiles.index(quantile)
    return raw_preds['prediction'][:, :, idx].detach().cpu().numpy()

median_preds = get_quantile_preds(raw_predictions, 0.5)[0]  # predict for the latest known series

# forecast dates beyond last date in dataset
last_date = btc['date'].iloc[-1]
future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=max_prediction_length)

# Plot with plotly
fig = go.Figure()

# entire historical series
fig.add_trace(go.Scatter(
    x=btc['date'], y=btc['value'],
    mode='lines',
    name='Historical'
))

# add forecasts for horizons
for horizon in [30, 60, 90]:
    fig.add_trace(go.Scatter(
        x=future_dates[:horizon],
        y=median_preds[:horizon],
        mode='lines+markers',
        name=f'Forecast {horizon}d'
    ))

fig.update_layout(
    title="Bitcoin Price Forecast (TFT)",
    xaxis_title="Date",
    yaxis_title="BTC-USD Closing Price",
    legend_title="Legend",
    template="plotly_white"
)

# Save and open
html_path = "btc_tft_forecast.html"
fig.write_html(html_path)
webbrowser.open("file://" + os.path.abspath(html_path))
