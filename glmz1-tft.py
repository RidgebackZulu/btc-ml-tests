# Complete Fixed Implementation (Version 3.0.1)

# Required Imports
import yfinance as yf
import pandas as pd
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, NaNLabelEncoder
from pytorch_forecasting.data import GroupNormalizer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from flask import Flask, render_template_string, Response, jsonify
import warnings
from sklearn.preprocessing import StandardScaler

# Configuration
warnings.filterwarnings("ignore")
pl.seed_everything(42)
torch.set_float32_matmul_precision('high')
CONFIG = {
    "HISTORICAL_DAYS": 400,
    "FORECAST_DAYS": 90,
    "LOOK_BACK": 30,
    "TRAIN_TEST_SPLIT": 0.8,
    "DEVICE": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "BATCH_SIZE": 32,
    "LEARNING_RATE": 0.001,
    "MAX_EPOCHS": 50
}

# 1. Enhanced Data Processing
def enhanced_feature_engineering(df):
    """Add additional technical indicators and temporal features"""
    df = df.copy()
    
    # Core technical indicators
    df['EMA_5'] = df['BTC_Close'].ewm(span=5).mean().shift(1)
    df['EMA_20'] = df['BTC_Close'].ewm(span=20).mean().shift(1)
    df['BB_upper'], df['BB_middle'], df['BB_lower'] = compute_bollinger_bands(df)
    df['MACD'] = compute_macd(df)
    df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
    df['Momentum'] = df['BTC_Close'] - df['BTC_Close'].shift(10)
    
    # Volatility measures
    df['ATR_14'] = compute_true_range(df).rolling(14).mean().shift(1)
    df['Volatility_30'] = df['BTC_Close'].pct_change().rolling(30).std().shift(1)
    
    # Sentiment features (example - can add actual sentiment sources)
    df['News_Sentiment'] = np.random.randn(len(df))  # Replace with actual data
    
    return df.ffill().bfill()

def compute_bollinger_bands(series, window=20):
    sma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    upper = sma + (std * 2)
    middle = sma
    lower = sma - (std * 2)
    return upper, middle, lower

def compute_macd(series, short_window=12, long_window=26):
    short_ema = series.ewm(span=short_window, adjust=False).mean()
    long_ema = series.ewm(span=long_window, adjust=False).mean()
    return short_ema - long_ema

# 2. corrected PyTorch Forecasting Setup
class BitcoinDataModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
    
    def setup(self, stage=None):
        # Raw data fetch
        btc = yf.download('BTC-USD', 
                        period=f"{self.config['HISTORICAL_DAYS'] + self.config['FORECAST_DAYS']}d",
                        progress=False)
        
        # Feature engineering
        df = btc[['Close']].rename(columns={'Close': 'BTC_Close'}).copy()
        df['Date'] = pd.to_datetime(btc.index)
        df.reset_index(drop=True, inplace=True)
        df = enhanced_feature_engineering(df)
        
        # Prepare time series
        self.time_idx = np.arange(len(df)).astype(str)
        self.dataset = TimeSeriesDataSet(
            data=df,
            time_idx="Date",  # Ensure datetime index is properly identified
            target="BTC_Close",
            group_ids=[],
            max_encoder_length=self.config['LOOK_BACK'],
            max_prediction_length=self.config['FORECAST_DAYS'],
            time_varying_known_categoricals=[],
            time_varying_known_reals=[
                'dayofweek', 'month', 'ATR_14', 'Volatility_30', 
                'SMA_7', 'SMA_30', 'EMA_5', 'EMA_20', 
                'BB_upper', 'BB_middle', 'BB_lower', 
                'MACD', 'MACD_signal', 'News_Sentiment'
            ],
            time_varying_unknown_reals=['BTC_Close', 'prev_close', 'returns', 'Momentum'],
            static_categoricals=[],
            static_reals=[],
            convert_time_index=True,
            fallback_normalizer=GroupNormalizer(
                groups=[],
                transformation='softplus'
            )
        )
    def train_dataloader(self):
        return self.dataset.to_dataloader(
            train=True,
            batch_size=self.config['BATCH_SIZE'],
            num_workers=0
        )

class BitcoinTFT(pl.LightningModule):
    def __init__(self, input_size, config):
        super().__init__()
        self.config = config
        self.model = TemporalFusionTransformer.from_dataset(
            self.dataset,
            hidden_size=64,
            attention_head_size=4,
            dropout=0.1,
            hidden_continuous_size=16,
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
            input_size=input_size,
            max_encoder_length=config["LOOK_BACK"],
            max_prediction_length=config["FORECAST_DAYS"]
        )
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch[0], batch[1]
        preds = self(x)
        loss = self.model.loss(preds, y)
        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch[0], batch[1]
        preds = self(x)
        loss = self.model.loss(preds, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        return {
            "optimizer": torch.optim.Adam(
                self.model.parameters(),
                lr=self.config['LEARNING_RATE'],
                weight_decay=1e-5
            ),
            "lr_scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=3
            )
        }

# 3. Fixed Prediction Module
class PredictionEngine:
    @staticmethod
    def generate_forecasts(model, dataset, config):
        try:
            # Create test dataset
            test_dataset = TimeSeriesDataSet.from_dataset(
                dataset,
                predict=True,
                stop_probability=1.0,
                max_encoder_length=config['LOOK_BACK'],
                max_prediction_length=config['FORECAST_DAYS']
            )
            
            # Get predictions
            raw_predictions, targets = model.predict(
                test_dataset,
                return_y=True,
                device=config['DEVICE']
            )
            
            # Process predictions
            quantiles = [0.05, 0.1, 0.5, 0.9, 0.95]
            results = []
            for q in quantiles:
                pred_values = raw_predictions.quantile_prediction[0, :, model.loss.quantiles.index(q)]
                forecast_dates = pd.date_range(
                    start=dataset.df['Date'].iloc[-1] + pd.Timedelta(days=1),
                    periods=config['FORECAST_DAYS']
                )
                results.append({
                    'quantile': int(q*100),
                    'dates': forecast_dates,
                    'values': pred_values.detach().numpy()
                })
            
            return pd.DataFrame({
                'date': pd.date_range(start=dataset.df['Date'].iloc[-1] + pd.Timedelta(days=1),
                          periods=config['FORECAST_DAYS']),
                'BTC_Close': raw_predictions.mean_prediction[0].detach().numpy(),
                'lower': raw_predictions.quantile_prediction[0, :, 0].detach().numpy(),
                'upper': raw_predictions.quantile_prediction[0, :, 2].detach().numpy()
            })
        
        except Exception as e:
            raise RuntimeError(f"Forecast generation failed: {str(e)}")

# 4. Visualization Enhancements
def create_dashboard Plot(historical_data, forecast_data):
    fig = make_subplots(
        rows=3, cols=1,
        vertical_spacing=0.05,
        subplot_titles=(
            'Bitcoin Price Forecast with Confidence Bands',
            'Technical Indicators (Last 90 Days)',
            'Volatility Analysis'
        )
    )

    # Main price plot
    fig.add_trace(
        go.Scatter(x=historical_data.index[-365:], y=historical_data['BTC_Close'],
                  name='Historical Prices', line=dict(color='#1f77b4')),
        row=1, col=1
    )

    # Forecast plot
    fig.add_trace(
        go.Scatter(x=forecast_data['date'], y=forecast_data['BTC_Close'],
                  name='Predicted Price', line=dict(color='#ff7f0e')),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=forecast_data['date'], y=forecast_data['lower'],
                  fill='tonexty', fillcolor='rgba(255,127,14,0.2)', name='90% Confidence Interval'),
        row=1, col=1
    )

    # Technical Indicators
    tech_ind = pd.DataFrame()
    tech_ind['RSI'] = compute_rsi(historical_data['BTC_Close'].tail(90))
    tech_ind['ATR'] = compute_true_range(historical_data['BTC_Close'].tail(90)).rolling(14).mean()
    tech_ind['SMA_30'] = historical_data['BTC_Close'].tail(90).rolling(30).mean()
    fig.add_trace(
        go.Scatter(x=tech_ind.index, y=tech_ind['RSI'], name='RSI (14d)'),
        row=2, col=1
    )
    
    # Volatility Analysis
    volatility = pd.DataFrame({
        '30d_Volatility': historical_data['BTC_Close'].pct_change().rolling(30).std(),
        '90d_Volatility': historical_data['BTC_Close'].pct_change().rolling(90).std(),
        '180d_Volatility': historical_data['BTC_Close'].pct_change().rolling(180).std()
    })
    
    fig.add_trace(
        go.Bar(x=volatility.columns, y=volatility.iloc[-1].values,
             name='Volatility', marker_color=['#2ca02c', '#d62728', '#9467bd']),
        row=3, col=1
    )

    # Layout enhancements
    fig.update_layout(
        height=1200,
        width=1200,
        template='plotly_dark',
        hovermode='x unified',
        showlegend=True,
        title={
            'text': '<b>Advanced Bitcoin Price Forecasting Dashboard<b>',
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': dict(size=26, color='white')
        }
    )

    return fig.to_html(full_html=False, include_plotlyjs='cdn')

# 5. Flask Application with Error Handling
app = Flask(__name__)
data_module = BitcoinDataModule(CONFIG)
engine = PredictionEngine()

@app.route('/')
def dashboard():
    try:
        # Train model
        model = BitcoinTFT(input_size=len(data_module.dataset.time_varying_known_reals), 
                         config=CONFIG)
        trainer = pl.Trainer(max_epochs=CONFIG['MAX_EPOCHS'])
        trainer.fit(model, datamodule=data_module)
        
        # Generate forecasts
        forecast_df = engine.generate_forecast(model, data_module, CONFIG)
        
        # Create historical dataset
        historical_data = data_module.dataset.data[-365:].copy()
        historical_data['Date'] = pd.to_datetime(historical_data['Date'])
        historical_data.set_index('Date', inplace=True)
        
        # Create visualization
        html_output = create_dashboard_plot(historical_data, forecast_df)
        
        return render_template_string('''
            <html>
            <head>
                <title>Bitcoin Forecast Dashboard</title>
                <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
                <style>
                    body {{ margin: 20px; color: white; }}
                    .container {{ max-width: 1400px; margin: 0 auto; }}
                    .footer {{ position: fixed; bottom: 10px; right: 10px; font-size: 12px; }}
                </style>
            </head>
            <body>
                <div class="container">
                    {{ plot|safe }}
                </div>
                <div class="footer">
                    <span>Last Updated: {{timestamp}}</span>
                    <span style="color: #ff7f0e;">▶ Auto-refresh (Every 5 mins)</span>
                </div>
            </body>
            </html>
        ''', plot=html_output, timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    except Exception as e:
        return Response(f"""
            <html><body>
            <h1 style='color: red;'>System Error</h1>
            <p>Error: {str(e)}</p>
            <p>Please try again later or contact support.</p>
            </body></html>
        """, mimetype='text/html', status=500)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

# Helper functions
def compute_rsi(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
    rs = gain / loss.replace(0, 1e-8)
    return 100 - (100 / (1 + rs))

def compute_true_range(high, low, close):
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

# Initial data download (can be moved to background task)
if __name__ == "__main__":
    data_module = BitcoinDataModule(CONFIG)
    model = BitcoinTFT(input_size=len(data_module.dataset.time_varying_known_reals), config=CONFIG)
    trainer = pl.Trainer(max_epochs=CONFIG['MAX_EPOCHS'], accelerator='cpu')
    trainer.fit(model, datamodule=data_module)
    forecast_df = engine.generate_forecast(model, data_module, CONFIG)
    historical_data = data_module.dataset.data[-365:].copy()
    create_dashboard_plot(historical_data, forecast_df)
