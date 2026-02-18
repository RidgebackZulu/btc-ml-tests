import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
import warnings
import requests
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping

warnings.filterwarnings('ignore')

def fetch_bitcoin_data_coingecko(days=350):
    """Fetch Bitcoin price data from CoinGecko API"""
    print("Fetching Bitcoin data from CoinGecko...")
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {'vs_currency': 'usd', 'days': days, 'interval': 'daily'}
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Error fetching data: {e}")
        raise
    
    data = response.json()
    df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['Volume'] = [v[1] for v in data['total_volumes']]
    df = df.drop('timestamp', axis=1)
    
    df['Open'] = df['price'].shift(1)
    df['High'] = df['price'] * 1.01
    df['Low'] = df['price'] * 0.99
    df['time_idx'] = range(len(df))
    df['group'] = 'Bitcoin'
    
    df['return_1d'] = df['price'].pct_change(1)
    for window in [7, 30]:
        df[f'volatility_{window}d'] = df['return_1d'].rolling(window=window).std()
        df[f'ma_{window}d'] = df['price'].rolling(window=window).mean()
    
    delta = df['price'].diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = -delta.clip(upper=0).rolling(window=14).mean()
    rs = gain / loss
    df['rsi_14d'] = 100 - (100 / (1 + rs))
    
    df['macd'] = (df['price'].ewm(span=12, adjust=False).mean() - 
                  df['price'].ewm(span=26, adjust=False).mean())
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    
    return df.dropna()

def prepare_data_for_tft(df, max_prediction_length=30, max_encoder_length=100):
    """Prepare data for Temporal Fusion Transformer"""
    total_days = len(df)
    max_encoder_length = min(max_encoder_length, total_days - max_prediction_length - 1)
    
    training_cutoff = df["time_idx"].max() - max_prediction_length
    
    training = TimeSeriesDataSet(
        df[df["time_idx"] <= training_cutoff],
        time_idx="time_idx",
        target="price",
        group_ids=["group"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        min_encoder_length=max_encoder_length // 2,
        static_categoricals=["group"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=[
            "price", "Volume", "return_1d", "volatility_7d", "volatility_30d",
            "ma_7d", "ma_30d", "rsi_14d", "macd", "macd_signal"
        ],
        target_normalizer=GroupNormalizer(groups=["group"])
    )
    
    validation = TimeSeriesDataSet.from_dataset(training, df, predict=True)
    
    batch_size = 16 if (torch.cuda.is_available() or torch.backends.mps.is_available()) else 4
    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    
    return training, validation, train_dataloader, val_dataloader, training_cutoff

# Custom LightningModule wrapper for the TFT model.
class TFTLightning(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # Forward pass through the underlying TFT.
        out = self.model(x)
        # If a tuple is returned, extract the first element.
        if isinstance(out, tuple):
            return out[0]
        return out

    def training_step(self, batch, batch_idx):
        x, y = batch
        # Ensure the model is in training mode.
        self.model.train()
        y_hat = self(x)
        # If y_hat is a tuple, extract the first element.
        if isinstance(y_hat, tuple):
            y_hat = y_hat[0]
        # Compute loss using the model's loss function.
        loss = self.model.loss(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        # Ensure the model is in eval mode for validation.
        self.model.eval()
        y_hat = self(x)
        if isinstance(y_hat, tuple):
            y_hat = y_hat[0]
        loss = self.model.loss(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        # Use the learning rate defined in the TFT model if available.
        lr = 0.03
        if hasattr(self.model, "hparams") and "learning_rate" in self.model.hparams:
            lr = self.model.hparams.learning_rate
        return torch.optim.Adam(self.parameters(), lr=lr)

    def predict(self, dataloader, **kwargs):
        self.eval()
        predictions = []
        with torch.no_grad():
            for batch in dataloader:
                x, _ = batch
                pred = self(x)
                predictions.append(pred.cpu())
        return torch.cat(predictions, dim=0)

def train_tft_model(train_dataloader, val_dataloader):
    """Train the Temporal Fusion Transformer model by wrapping it in a LightningModule."""
    device = (torch.device("mps") if torch.backends.mps.is_available() else 
              torch.device("cuda") if torch.cuda.is_available() else 
              torch.device("cpu"))
    print(f"Using device: {device}")
    
    # Create the TFT model.
    tft = TemporalFusionTransformer.from_dataset(
        train_dataloader.dataset,
        learning_rate=0.03,
        hidden_size=16,
        attention_head_size=1,
        dropout=0.1,
        hidden_continuous_size=8,
        loss=QuantileLoss(),
        optimizer="adam"
    )
    tft.to(device)
    
    # Wrap the model so that it is a valid LightningModule.
    model = TFTLightning(tft)
    
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=5)
    trainer = pl.Trainer(
        max_epochs=20,
        accelerator="auto",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[early_stop_callback],
        enable_progress_bar=True,
    )
    
    trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    return model, trainer

def make_predictions(model, df, training, training_cutoff, prediction_lengths=[30]):
    """Make predictions for different horizons."""
    predictions = {}
    
    for pred_length in prediction_lengths:
        pred_dataset = TimeSeriesDataSet.from_dataset(
            training, df, predict=True, max_prediction_length=pred_length
        )
        pred_dataloader = pred_dataset.to_dataloader(train=False, batch_size=1, num_workers=0)
        
        with torch.no_grad():
            prediction = model.predict(pred_dataloader)
            predictions[pred_length] = {'median': prediction.numpy().flatten()}
    
    actual_prices = df[df["time_idx"] > training_cutoff]["price"].values
    return predictions, actual_prices

def create_interactive_chart(df, predictions, training_cutoff):
    """Create an interactive chart with predictions."""
    fig = go.Figure()
    last_date = df['date'].iloc[training_cutoff]
    
    fig.add_trace(go.Scatter(x=df['date'], y=df['price'], name='Historical'))
    
    for pred_length, pred_values in predictions.items():
        future_dates = [last_date + timedelta(days=i+1) for i in range(pred_length)]
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=pred_values['median'],
            name=f'{pred_length}-Day Forecast',
            line=dict(dash='dash')
        ))
    
    fig.update_layout(
        title='Bitcoin Price Forecast',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        template='plotly_white',
        xaxis=dict(rangeslider=dict(visible=True))
    )
    
    output_file = "bitcoin_forecast.html"
    fig.write_html(output_file)
    return fig, output_file

def main():
    """Main function."""
    try:
        df = fetch_bitcoin_data_coingecko()
        training, validation, train_dl, val_dl, cutoff = prepare_data_for_tft(df)
        model, trainer = train_tft_model(train_dl, val_dl)
        predictions, actual = make_predictions(model, df, training, cutoff)
        fig, chart_file = create_interactive_chart(df, predictions, cutoff)
        
        print(f"Forecast complete! Open '{chart_file}' in your browser.")
        return chart_file
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
