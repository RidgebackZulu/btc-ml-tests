import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html
import warnings
warnings.filterwarnings('ignore')

def fetch_bitcoin_data(days=365*2):
    """Fetch Bitcoin price data for the specified number of days"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    print(f"Fetching Bitcoin data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    
    btc_data = yf.download('BTC-USD', start=start_date, end=end_date)
    
    # Prepare the dataframe
    df = btc_data.reset_index()
    df.rename(columns={'Date': 'date', 'Close': 'price'}, inplace=True)
    df = df[['date', 'price']]
    
    # Add time features
    df['time_idx'] = (df['date'] - df['date'].min()).dt.days
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    
    # Add group ID (just one group for BTC)
    df['series_id'] = 0
    
    return df

def prepare_data(df, max_prediction_length=90, max_encoder_length=365):
    """Prepare data for the TFT model"""
    
    # Split data into training and validation sets
    training_cutoff = df["time_idx"].max() - max_prediction_length

    # Create the training dataset
    training = TimeSeriesDataSet(
        data=df[df["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target="price",
        group_ids=["series_id"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        static_categoricals=[],
        static_reals=[],
        time_varying_known_categoricals=["month", "day_of_week", "day_of_month"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=["price"],
        target_normalizer=GroupNormalizer(
            groups=["series_id"], transformation="softplus"
        ),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    # Create validation and test datasets
    validation = TimeSeriesDataSet.from_dataset(training, df, min_prediction_idx=training_cutoff + 1)
    
    # Create dataloaders
    train_dataloader = training.to_dataloader(batch_size=16, num_workers=0, shuffle=True)
    val_dataloader = validation.to_dataloader(batch_size=16, num_workers=0, shuffle=False)
    
    return training, train_dataloader, val_dataloader

def train_model(train_dataloader, val_dataloader, training):
    """Train the Temporal Fusion Transformer model"""
    
    # Configure model
    pl.seed_everything(42)
    
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="auto",
        gradient_clip_val=0.1,
        limit_train_batches=50,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=5, mode="min"),
            LearningRateMonitor()
        ],
        enable_model_summary=True,
    )
    
    # Create model
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=32,
        attention_head_size=1,
        dropout=0.1,
        hidden_continuous_size=16,
        loss=torch.nn.MSELoss(),
    )
    
    # Train the model
    print("Training model...")
    trainer.fit(
        tft,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )
    
    # Load the best model
    best_model_path = trainer.checkpoint_callback.best_model_path
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
    
    return best_tft

def make_predictions(model, df, training, prediction_lengths=[30, 60, 90]):
    """Make predictions for different time horizons"""
    
    # Create a dictionary to hold predictions for different horizons
    predictions = {}
    
    for pred_length in prediction_lengths:
        print(f"Making predictions for {pred_length} days ahead...")
        
        # Create a prediction dataset with the desired prediction length
        prediction_dataset = TimeSeriesDataSet.from_dataset(
            training, 
            df, 
            min_prediction_idx=df["time_idx"].max() + 1 - pred_length,
            max_prediction_length=pred_length
        )
        
        pred_dataloader = prediction_dataset.to_dataloader(batch_size=1, num_workers=0, shuffle=False)
        
        # Make predictions
        raw_predictions = model.predict(pred_dataloader, return_x=True, return_y=True)
        
        # Process predictions
        x, out = raw_predictions
        predictions[pred_length] = out
    
    return predictions

def create_visualization(df, predictions, prediction_lengths=[30, 60, 90]):
    """Create interactive visualization with Plotly and Dash"""
    
    # Get the dates for future predictions
    last_date = df['date'].max()
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=max(prediction_lengths), freq='D')
    
    # Create a plotly figure
    fig = make_subplots(specs=[[{"secondary_y": False}]])
    
    # Add historical data
    fig.add_trace(
        go.Scatter(
            x=df['date'], 
            y=df['price'], 
            mode='lines', 
            name='Historical Bitcoin Price',
            line=dict(color='blue')
        )
    )
    
    # Add predictions for each time horizon
    colors = ['red', 'green', 'purple']
    
    for i, pred_length in enumerate(prediction_lengths):
        pred_output = predictions[pred_length]
        
        # Extract median prediction and quantiles
        pred_dates = future_dates[:pred_length]
        median_prediction = pred_output.prediction_median.squeeze().tolist()
        lower_quantile = pred_output.prediction_quantiles.squeeze()[0.1].tolist()
        upper_quantile = pred_output.prediction_quantiles.squeeze()[0.9].tolist()
        
        # Add the median prediction line
        fig.add_trace(
            go.Scatter(
                x=pred_dates, 
                y=median_prediction, 
                mode='lines', 
                name=f'{pred_length}-Day Prediction',
                line=dict(color=colors[i])
            )
        )
        
        # Add confidence interval
        fig.add_trace(
            go.Scatter(
                x=pd.concat([pd.Series(pred_dates), pd.Series(pred_dates[::-1])]),
                y=lower_quantile + upper_quantile[::-1],
                fill='toself',
                fillcolor=f'rgba({",".join(map(str, plt.cm.colors.to_rgba(colors[i])[:3] + (0.2,)))}))',
                line=dict(color='rgba(255,255,255,0)'),
                name=f'{pred_length}-Day Confidence Interval'
            )
        )
    
    # Update layout
    fig.update_layout(
        title='Bitcoin Price Prediction with Temporal Fusion Transformer',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Create Dash app
    app = Dash(__name__)
    
    app.layout = html.Div([
        html.H1("Bitcoin Price Prediction with Temporal Fusion Transformer"),
        dcc.Graph(id='btc-prediction-graph', figure=fig),
        html.Div([
            html.H4("Model Details"),
            html.P("This visualization shows Bitcoin price predictions using the Temporal Fusion Transformer model."),
            html.P("The model was trained on the last 365 days of daily Bitcoin prices."),
            html.P("Three prediction horizons are shown: 30, 60, and 90 days into the future."),
            html.P("The shaded areas represent the 80% confidence intervals for each prediction."),
            html.P(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        ])
    ])
    
    return app

def main():
    # Fetch data
    df = fetch_bitcoin_data()
    print(f"Fetched {len(df)} days of Bitcoin price data")
    
    # Prepare data
    training, train_dataloader, val_dataloader = prepare_data(df)
    
    # Train model
    model = train_model(train_dataloader, val_dataloader, training)
    
    # Make predictions
    prediction_lengths = [30, 60, 90]
    predictions = make_predictions(model, df, training, prediction_lengths)
    
    # Create and run visualization
    app = create_visualization(df, predictions, prediction_lengths)
    
    # Run the app
    print("Starting web server for interactive visualization...")
    app.run_server(debug=True)

if __name__ == "__main__":
    main()
