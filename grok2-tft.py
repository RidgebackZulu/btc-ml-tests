import pandas as pd
import numpy as np
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, Baseline
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import MAE, RMSE
from flask import Flask, render_template_string
import plotly.graph_objects as go
import plotly.io as pio
from datetime import datetime, timedelta

# Fetch Bitcoin data (you need to implement this or use an API)
def fetch_bitcoin_data(days=365):
    # Here, you would typically use an API to fetch real-time data. For this example, we'll simulate data.
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    prices = np.random.randn(len(date_range)).cumsum() + 10000  # Simulating a price trend starting at 10,000 USD
    return pd.DataFrame({
        'time': date_range,
        'price': prices
    })

# Prepare data for TFT
def prepare_data_for_tft(df):
    df['time_idx'] = (df['time'] - df['time'].min()).dt.days
    df['group'] = 'Bitcoin'
    df.sort_values('time', inplace=True)
    
    max_prediction_length = 90  # Predicting 90 days into the future
    max_encoder_length = 365  # Using 365 days of history

    print(f"Before filtering, df shape: {df.shape}")
    
    filtered_df = df[lambda x: x.time_idx <= df['time_idx'].max() - max_prediction_length]
    print(f"After filtering, df shape: {filtered_df.shape}")

    if len(filtered_df) == 0:
        print("No data left after filtering! Adjusting filter conditions.")
        filtered_df = df  # Fallback to use all data if filtering removes everything
    
    train = TimeSeriesDataSet(
        filtered_df,
        time_idx="time_idx",
        target="price",
        group_ids=["group"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["price"],
        target_normalizer=GroupNormalizer(
            groups=["group"], transformation="softplus"
        ),
    )

    val = TimeSeriesDataSet.from_dataset(train, df, predict=True, stop_randomization=True)

    return train, val

# Train TFT model
def train_tft(train_data):
    batch_size = 128
    train_dataloader = train_data.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    
    tft = TemporalFusionTransformer.from_dataset(
        train_data,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.1,
        loss=RMSE()
    )
    
    trainer = pl.Trainer(max_epochs=5, gpus=0, gradient_clip_val=0.1)
    trainer.fit(
        tft,
        train_dataloaders=train_dataloader,
    )
    
    return tft

# Predict and generate chart
def predict_and_chart(model, val_data, df):
    val_dataloader = val_data.to_dataloader(train=False, batch_size=128, num_workers=0)
    predictions = model.predict(val_dataloader, return_index=True, return_x=True)
    
    # Create a DataFrame for predictions
    pred_df = pd.DataFrame({
        'time': df['time'].iloc[-90:],
        'predicted_price': predictions[0][:, 0].numpy()
    })
    
    # Merge with actual data
    all_data = pd.concat([df, pred_df], ignore_index=True)
    
    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['time'], y=df['price'], mode='lines', name='Actual Price'))
    fig.add_trace(go.Scatter(x=pred_df['time'], y=pred_df['predicted_price'], mode='lines', name='Predicted Price'))
    
    fig.update_layout(
        title='Bitcoin Price Prediction',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        legend_title='Legend',
    )
    return pio.to_html(fig, full_html=False)

# Flask app for serving the web page
app = Flask(__name__)

@app.route('/')
def index():
    df = fetch_bitcoin_data()
    train_data, val_data = prepare_data_for_tft(df)
    model = train_tft(train_data)
    chart_html = predict_and_chart(model, val_data, df)
    
    html_template = '''
    <html>
    <head>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    </head>
    <body>
        <h1>Bitcoin Price Prediction</h1>
        <div id="chart" style="width:100%; height:600px;"></div>
        <script>
        var graphs = {{ chart_html | safe }};
        Plotly.plot('chart', graphs, {});
        </script>
    </body>
    </html>
    '''
    return render_template_string(html_template, chart_html=chart_html)

if __name__ == '__main__':
    app.run(debug=True)