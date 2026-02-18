from pycoingecko import CoinGeckoAPI
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import torch
import pytorch_lightning as pl
import plotly.graph_objs as go

# 1. Fetch the last 365 days of Bitcoin prices using CoinGecko API
cg = CoinGeckoAPI()
data = cg.get_coin_market_chart_by_id(id='bitcoin', vs_currency='usd', days=365)
prices_data = data['prices']
# Convert to DataFrame
df = pd.DataFrame(prices_data, columns=['timestamp', 'price'])
df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
prices = df[['date', 'price']]

# 2. Prepare the data with additional features
prices['day_of_week'] = prices['date'].dt.dayofweek
prices['month'] = prices['date'].dt.month
prices['time_idx'] = (prices['date'] - prices['date'].min()).dt.days
prices['group'] = 0  # Single time series identifier

# 3. Set parameters for the TFT model
max_encoder_length = 30    # Number of past days used as input
max_prediction_length = 90 # Number of days to predict ahead
training_cutoff = prices['time_idx'].max() - 90  # Split for training

# 4. Create training dataset
training = TimeSeriesDataSet(
    prices[prices['time_idx'] <= training_cutoff],
    time_idx='time_idx',
    target='price',
    group_ids=['group'],
    min_encoder_length=0,
    max_encoder_length=max_encoder_length,
    min_prediction_length=1,
    max_prediction_length=max_prediction_length,
    time_varying_known_categoricals=['day_of_week', 'month'],
    time_varying_unknown_reals=['price'],
    target_normalizer=GroupNormalizer(groups=['group']),
)

# 5. Create dataloader for training
batch_size = 64
train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)

# 6. Define the Temporal Fusion Transformer model
tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=16,
    attention_head_size=1,
    dropout=0.1,
    hidden_continuous_size=8,
    output_size=7,  # Number of quantiles for prediction
    loss=QuantileLoss(),
    optimizer="Ranger"
)

# 7. Train the model
trainer = pl.Trainer(
    max_epochs=30,
    gpus=0,  # Use CPU; set to 1 for GPU if available
)
trainer.fit(tft, train_dataloaders=train_dataloader)

# 8. Prepare data for prediction (last 30 days + next 90 days)
last_data = prices.tail(max_encoder_length)
last_date = prices['date'].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=90, freq='D')
future_df = pd.DataFrame({
    'date': future_dates,
    'time_idx': range(prices['time_idx'].max() + 1, prices['time_idx'].max() + 91),
    'group': 0,
    'day_of_week': future_dates.dayofweek,
    'month': future_dates.month,
    'price': [float('nan')] * 90  # Placeholder for unknown prices
})
prediction_data = pd.concat([last_data, future_df], ignore_index=True)

# 9. Create prediction dataset and dataloader
prediction_dataset = TimeSeriesDataSet.from_dataset(
    training,
    prediction_data,
    predict=True,
    stop_randomization=True
)
prediction_dataloader = prediction_dataset.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

# 10. Make predictions
prediction = tft.predict(prediction_dataloader, return_y=False)
pred_prices = prediction[0, :, 3].cpu().numpy()  # Extract median (50th percentile) prediction

# 11. Create interactive Plotly chart
# Historical prices trace
hist_trace = go.Scatter(
    x=prices['date'],
    y=prices['price'],
    mode='lines',
    name='Historical'
)

# Predicted prices trace
pred_trace = go.Scatter(
    x=future_dates,
    y=pred_prices,
    mode='lines',
    name='Prediction'
)

# Combine traces into figure
fig = go.Figure(data=[hist_trace, pred_trace])
fig.update_layout(
    title='Bitcoin Price Prediction',
    xaxis_title='Date',
    yaxis_title='Price (USD)',
    hovermode='x unified'
)

# Add annotations for 30, 60, and 90-day predictions
for days in [30, 60, 90]:
    pred_date = future_dates[days - 1]
    pred_price = pred_prices[days - 1]
    fig.add_annotation(
        x=pred_date,
        y=pred_price,
        text=f"{days} days: ${pred_price:.2f}",
        showarrow=True,
        arrowhead=1
    )

# 12. Save the chart as an interactive HTML file
fig.write_html('bitcoin_prediction.html')
print("Interactive chart saved as 'bitcoin_prediction.html'")