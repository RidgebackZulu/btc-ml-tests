import numpy as np
import pandas as pd
import requests
import json
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import seaborn as sns
import time

# Install pandas-ta if not available
try:
    import pandas_ta as ta
except ImportError:
    print("Installing pandas-ta...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas-ta"])
    import pandas_ta as ta

warnings.filterwarnings('ignore')

class BitcoinPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
        self.models = {}
        self.feature_columns = []
        
    def fetch_data_alphavantage(self, symbol="BTC", api_key=None):
        """Fetch cryptocurrency data from Alpha Vantage API"""
        if not api_key:
            print("⚠️  No Alpha Vantage API key provided. Get free key at: https://www.alphavantage.co/support/#api-key")
            return None
            
        url = f'https://www.alphavantage.co/query?function=DIGITAL_CURRENCY_DAILY&symbol={symbol}&market=USD&apikey={api_key}'
        
        try:
            response = requests.get(url)
            data = response.json()
            
            if 'Error Message' in data or 'Note' in data:
                print(f"Alpha Vantage API Error: {data}")
                return None
                
            time_series = data['Time Series (Digital Currency Daily)']
            
            # Convert to DataFrame
            df_data = []
            for date, values in time_series.items():
                df_data.append({
                    'Date': pd.to_datetime(date),
                    'Open': float(values['1a. open (USD)']),
                    'High': float(values['2a. high (USD)']),
                    'Low': float(values['3a. low (USD)']),
                    'Close': float(values['4a. close (USD)']),
                    'Volume': float(values['5. volume'])
                })
            
            df = pd.DataFrame(df_data)
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            
            return df
            
        except Exception as e:
            print(f"Error fetching data from Alpha Vantage: {e}")
            return None
    
    def fetch_data_coinapi(self, symbol="BTC", api_key=None):
        """Fetch cryptocurrency data from CoinAPI"""
        if not api_key:
            print("⚠️  No CoinAPI key provided. Get free key at: https://www.coinapi.io/")
            return None
            
        headers = {'X-CoinAPI-Key': api_key}
        end_date = datetime.now()
        start_date = end_date - timedelta(days=1825)  # 5 years
        
        url = f'https://rest.coinapi.io/v1/ohlcv/BTC/USD/history?period_id=1DAY&time_start={start_date.isoformat()}&time_end={end_date.isoformat()}'
        
        try:
            response = requests.get(url, headers=headers)
            data = response.json()
            
            if 'error' in data:
                print(f"CoinAPI Error: {data['error']}")
                return None
                
            # Convert to DataFrame
            df_data = []
            for item in data:
                df_data.append({
                    'Date': pd.to_datetime(item['time_period_start']),
                    'Open': item['price_open'],
                    'High': item['price_high'],
                    'Low': item['price_low'],
                    'Close': item['price_close'],
                    'Volume': item['volume_traded']
                })
            
            df = pd.DataFrame(df_data)
            df.set_index('Date', inplace=True)
            df.sort_index(inplace=True)
            
            return df
            
        except Exception as e:
            print(f"Error fetching data from CoinAPI: {e}")
            return None
    
    def generate_sample_data(self, days=1825):
        """Generate realistic sample Bitcoin data for demonstration"""
        print("🔄 Generating sample Bitcoin data for demonstration...")
        
        # Start with a base price and generate realistic price movements
        np.random.seed(42)  # For reproducible results
        
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        # Generate realistic Bitcoin price data using geometric Brownian motion
        initial_price = 30000  # Starting price
        drift = 0.0003  # Slight upward trend
        volatility = 0.04  # Daily volatility
        
        # Generate random price movements
        returns = np.random.normal(drift, volatility, days)
        prices = [initial_price]
        
        for i in range(1, days):
            price_change = prices[i-1] * returns[i]
            new_price = prices[i-1] + price_change
            prices.append(max(new_price, 1000))  # Minimum price floor
        
        # Add some realistic cycles and trends
        trend_factor = np.sin(np.arange(days) * 2 * np.pi / 365) * 0.1  # Annual cycle
        cycle_factor = np.sin(np.arange(days) * 2 * np.pi / 120) * 0.05  # 4-month cycle
        
        adjusted_prices = []
        for i, price in enumerate(prices):
            adjustment = 1 + trend_factor[i] + cycle_factor[i]
            adjusted_prices.append(price * adjustment)
        
        # Create OHLCV data
        df_data = []
        for i, date in enumerate(dates):
            close = adjusted_prices[i]
            volatility_factor = np.random.uniform(0.98, 1.02)
            
            # Generate realistic OHLC based on close price
            open_price = close * np.random.uniform(0.995, 1.005)
            high = max(open_price, close) * np.random.uniform(1.001, 1.02)
            low = min(open_price, close) * np.random.uniform(0.98, 0.999)
            volume = np.random.uniform(20000, 80000) * (1 + abs(returns[i]) * 10)
            
            df_data.append({
                'Date': date,
                'Open': open_price,
                'High': high,
                'Low': low,
                'Close': close,
                'Volume': volume
            })
        
        df = pd.DataFrame(df_data)
        df.set_index('Date', inplace=True)
        
        # Add market context data (S&P 500, Gold, DXY proxies)
        df['SPY'] = df['Close'] * np.random.uniform(0.1, 0.15, len(df)) + np.random.normal(0, 5, len(df))
        df['Gold'] = 1800 + np.cumsum(np.random.normal(0, 2, len(df)))
        df['DXY'] = 100 + np.cumsum(np.random.normal(0, 0.3, len(df)))
        
        return df
    
    def fetch_data(self, source="auto", api_key=None):
        """Fetch Bitcoin data from various sources"""
        print("Fetching Bitcoin data...")
        
        data = None
        
        if source == "auto" or source == "alphavantage":
            print("📡 Trying Alpha Vantage API...")
            data = self.fetch_data_alphavantage(api_key=api_key)
            
        if data is None and (source == "auto" or source == "coinapi"):
            print("📡 Trying CoinAPI...")
            data = self.fetch_data_coinapi(api_key=api_key)
            
        if data is None:
            print("⚠️  Could not fetch real data. Using sample data for demonstration.")
            print("For real predictions, get a free API key from:")
            print("- Alpha Vantage: https://www.alphavantage.co/support/#api-key")
            print("- CoinAPI: https://www.coinapi.io/")
            data = self.generate_sample_data()
        
        return data
    
    def create_technical_features(self, data):
        """Create comprehensive technical indicators"""
        print("Creating technical features...")
        df = data.copy()
        
        # Price-based features
        df['Returns'] = df['Close'].pct_change()
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        df['Price_Range'] = (df['High'] - df['Low']) / df['Close']
        df['Body_Size'] = abs(df['Close'] - df['Open']) / df['Close']
        
        # Moving averages
        for period in [5, 10, 20, 50, 100, 200]:
            df[f'MA_{period}'] = df['Close'].rolling(window=period).mean()
            df[f'MA_Ratio_{period}'] = df['Close'] / df[f'MA_{period}']
        
        # Exponential moving averages
        for period in [12, 26, 50]:
            df[f'EMA_{period}'] = df['Close'].ewm(span=period).mean()
        
        # Technical indicators using pandas-ta
        # Momentum indicators
        df['RSI'] = ta.rsi(df['Close'], length=14)
        df['RSI_30'] = ta.rsi(df['Close'], length=30)
        
        # MACD
        macd_data = ta.macd(df['Close'])
        df['MACD'] = macd_data['MACD_12_26_9']
        df['MACD_Signal'] = macd_data['MACDs_12_26_9']
        df['MACD_Hist'] = macd_data['MACDh_12_26_9']
        
        # Stochastic
        stoch_data = ta.stoch(df['High'], df['Low'], df['Close'])
        df['Stoch_K'] = stoch_data['STOCHk_14_3_3']
        df['Stoch_D'] = stoch_data['STOCHd_14_3_3']
        
        df['Williams_R'] = ta.willr(df['High'], df['Low'], df['Close'])
        df['ROC'] = ta.roc(df['Close'], length=10)
        df['MOM'] = ta.mom(df['Close'], length=10)
        
        # Volatility indicators
        df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
        
        # Bollinger Bands
        bb_data = ta.bbands(df['Close'])
        df['Bollinger_Upper'] = bb_data['BBU_20_2.0']
        df['Bollinger_Middle'] = bb_data['BBM_20_2.0']
        df['Bollinger_Lower'] = bb_data['BBL_20_2.0']
        df['Bollinger_Width'] = (df['Bollinger_Upper'] - df['Bollinger_Lower']) / df['Bollinger_Middle']
        df['Bollinger_Position'] = (df['Close'] - df['Bollinger_Lower']) / (df['Bollinger_Upper'] - df['Bollinger_Lower'])
        
        # Volume indicators
        df['OBV'] = ta.obv(df['Close'], df['Volume'])
        df['AD'] = ta.ad(df['High'], df['Low'], df['Close'], df['Volume'])
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # Trend indicators
        df['ADX'] = ta.adx(df['High'], df['Low'], df['Close'], length=14)['ADX_14']
        df['CCI'] = ta.cci(df['High'], df['Low'], df['Close'], length=14)
        
        # Aroon
        aroon_data = ta.aroon(df['High'], df['Low'])
        df['AROON_UP'] = aroon_data['AROONU_14']
        df['AROON_DOWN'] = aroon_data['AROOND_14']
        
        # Pattern recognition (simplified)
        df['Upper_Shadow'] = df['High'] - np.maximum(df['Open'], df['Close'])
        df['Lower_Shadow'] = np.minimum(df['Open'], df['Close']) - df['Low']
        
        # Market context features
        df['SPY_Returns'] = df['SPY'].pct_change()
        df['Gold_Returns'] = df['Gold'].pct_change()
        df['DXY_Returns'] = df['DXY'].pct_change()
        
        # Correlation features
        for window in [30, 60]:
            df[f'BTC_SPY_Corr_{window}'] = df['Returns'].rolling(window).corr(df['SPY_Returns'])
            df[f'BTC_Gold_Corr_{window}'] = df['Returns'].rolling(window).corr(df['Gold_Returns'])
        
        # Volatility features
        for window in [10, 30, 60]:
            df[f'Volatility_{window}'] = df['Returns'].rolling(window).std()
            df[f'Price_Std_{window}'] = df['Close'].rolling(window).std()
        
        # Time-based features
        df['Day_of_Week'] = df.index.dayofweek
        df['Month'] = df.index.month
        df['Quarter'] = df.index.quarter
        df['Year'] = df.index.year
        df['Days_Since_2020'] = (df.index - pd.Timestamp('2020-01-01')).days
        
        return df.dropna()
    
    def prepare_sequences(self, data, sequence_length=60, prediction_days=[3, 60, 90]):
        """Prepare sequences for LSTM training"""
        print("Preparing sequences for LSTM...")
        
        # Select features for training
        feature_columns = [col for col in data.columns if col not in ['Open', 'High', 'Low', 'Volume', 'Adj Close']]
        self.feature_columns = feature_columns
        
        # Scale features
        features_scaled = self.scaler.fit_transform(data[feature_columns])
        
        # Scale target (Close price)
        target_scaled = self.price_scaler.fit_transform(data[['Close']])
        
        sequences = []
        targets = {days: [] for days in prediction_days}
        
        for i in range(sequence_length, len(features_scaled)):
            sequences.append(features_scaled[i-sequence_length:i])
            
            for days in prediction_days:
                if i + days < len(target_scaled):
                    targets[days].append(target_scaled[i + days][0])
                else:
                    targets[days].append(target_scaled[-1][0])  # Use last available price
        
        return np.array(sequences), targets, data[feature_columns]
    
    def build_lstm_model(self, input_shape, output_size=1):
        """Build advanced LSTM model"""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            BatchNormalization(),
            
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            Dense(50, activation='relu'),
            Dropout(0.1),
            Dense(25, activation='relu'),
            Dense(output_size)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train_ensemble_models(self, X_train, y_train, X_test, y_test):
        """Train ensemble of traditional ML models"""
        print("Training ensemble models...")
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'LinearRegression': LinearRegression()
        }
        
        ensemble_predictions = []
        
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            ensemble_predictions.append(pred)
            self.models[name] = model
            
            mse = mean_squared_error(y_test, pred)
            print(f"{name} MSE: {mse:.6f}")
        
        # Create ensemble prediction (average)
        ensemble_pred = np.mean(ensemble_predictions, axis=0)
        return ensemble_pred
    
    def train_models(self, data, test_size=0.2, sequence_length=60):
        """Train all models"""
        print("Starting model training...")
        
        # Prepare data
        sequences, targets, features_df = self.prepare_sequences(data, sequence_length)
        
        # Split data
        split_idx = int(len(sequences) * (1 - test_size))
        
        X_train_seq, X_test_seq = sequences[:split_idx], sequences[split_idx:]
        
        predictions = {}
        
        for days in [3, 60, 90]:
            print(f"\nTraining models for {days}-day prediction...")
            
            y_train, y_test = np.array(targets[days][:split_idx]), np.array(targets[days][split_idx:])
            
            # Ensure we have matching lengths
            min_len = min(len(X_test_seq), len(y_test))
            X_test_seq_adj = X_test_seq[:min_len]
            y_test_adj = y_test[:min_len]
            
            # Train LSTM
            print(f"Training LSTM for {days}-day prediction...")
            lstm_model = self.build_lstm_model((sequence_length, len(self.feature_columns)))
            
            callbacks = [
                EarlyStopping(patience=10, restore_best_weights=True),
                ReduceLROnPlateau(patience=5, factor=0.5)
            ]
            
            history = lstm_model.fit(
                X_train_seq[:len(y_train)], y_train,
                epochs=50,
                batch_size=32,
                validation_split=0.2,
                callbacks=callbacks,
                verbose=0
            )
            
            lstm_pred = lstm_model.predict(X_test_seq_adj).flatten()
            
            # Train ensemble on last features (for non-sequence models)
            X_train_last = X_train_seq[:len(y_train), -1, :]  # Last timestep
            X_test_last = X_test_seq_adj[:, -1, :]  # Last timestep
            
            ensemble_pred = self.train_ensemble_models(X_train_last, y_train, X_test_last, y_test_adj)
            
            # Combine LSTM and ensemble predictions
            combined_pred = 0.6 * lstm_pred + 0.4 * ensemble_pred
            
            # Calculate metrics
            mse = mean_squared_error(y_test_adj, combined_pred)
            mae = mean_absolute_error(y_test_adj, combined_pred)
            r2 = r2_score(y_test_adj, combined_pred)
            
            print(f"{days}-day prediction - MSE: {mse:.6f}, MAE: {mae:.6f}, R²: {r2:.4f}")
            
            # Store model and predictions
            self.models[f'LSTM_{days}'] = lstm_model
            predictions[days] = {
                'lstm': lstm_pred,
                'ensemble': ensemble_pred,
                'combined': combined_pred,
                'actual': y_test_adj,
                'metrics': {'mse': mse, 'mae': mae, 'r2': r2}
            }
        
        return predictions
    
    def predict_future(self, data, days_ahead=[3, 60, 90]):
        """Make future predictions"""
        print("Making future predictions...")
        
        # Prepare last sequence
        features_df = data[self.feature_columns]
        features_scaled = self.scaler.transform(features_df)
        last_sequence = features_scaled[-60:].reshape(1, 60, -1)
        
        predictions = {}
        current_price = data['Close'].iloc[-1]
        
        for days in days_ahead:
            # LSTM prediction
            lstm_pred_scaled = self.models[f'LSTM_{days}'].predict(last_sequence)[0][0]
            lstm_pred_price = self.price_scaler.inverse_transform([[lstm_pred_scaled]])[0][0]
            
            # Ensemble prediction (using last timestep)
            last_features = features_scaled[-1].reshape(1, -1)
            ensemble_preds = []
            
            for model_name in ['RandomForest', 'GradientBoosting', 'LinearRegression']:
                pred_scaled = self.models[model_name].predict(last_features)[0]
                pred_price = self.price_scaler.inverse_transform([[pred_scaled]])[0][0]
                ensemble_preds.append(pred_price)
            
            ensemble_pred_price = np.mean(ensemble_preds)
            
            # Combined prediction
            combined_pred_price = 0.6 * lstm_pred_price + 0.4 * ensemble_pred_price
            
            # Calculate percentage change
            pct_change = ((combined_pred_price - current_price) / current_price) * 100
            
            predictions[days] = {
                'predicted_price': combined_pred_price,
                'current_price': current_price,
                'change_pct': pct_change,
                'change_abs': combined_pred_price - current_price,
                'lstm_price': lstm_pred_price,
                'ensemble_price': ensemble_pred_price
            }
        
        return predictions
    
    def plot_predictions(self, predictions_history, data):
        """Plot prediction results"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Bitcoin Price Prediction Analysis', fontsize=16)
        
        # Plot 1: Actual vs Predicted for each timeframe
        for i, days in enumerate([3, 60, 90]):
            ax = axes[0, 0] if i == 0 else axes[0, 1] if i == 1 else axes[1, 0]
            
            actual = self.price_scaler.inverse_transform(predictions_history[days]['actual'].reshape(-1, 1)).flatten()
            predicted = self.price_scaler.inverse_transform(predictions_history[days]['combined'].reshape(-1, 1)).flatten()
            
            ax.scatter(actual, predicted, alpha=0.6, label=f'{days}-day')
            ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
            ax.set_xlabel('Actual Price')
            ax.set_ylabel('Predicted Price')
            ax.set_title(f'{days}-day Prediction Accuracy')
            ax.legend()
            
            # Add R² score
            r2 = predictions_history[days]['metrics']['r2']
            ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes, 
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Plot 2: Recent price history
        ax = axes[1, 1]
        recent_data = data.tail(365)  # Last year
        ax.plot(recent_data.index, recent_data['Close'], label='BTC Price', linewidth=2)
        ax.set_title('Recent Bitcoin Price History')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price (USD)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """Main execution function"""
    print("🚀 Advanced Bitcoin Price Prediction System")
    print("=" * 50)
    
    # Configuration
    ALPHAVANTAGE_API_KEY = None  # Add your Alpha Vantage API key here
    COINAPI_KEY = None          # Add your CoinAPI key here
    
    # You can get free API keys from:
    # Alpha Vantage: https://www.alphavantage.co/support/#api-key
    # CoinAPI: https://www.coinapi.io/
    
    # Initialize predictor
    predictor = BitcoinPredictor()
    
    try:
        # Fetch and prepare data
        raw_data = predictor.fetch_data(api_key=ALPHAVANTAGE_API_KEY)
        processed_data = predictor.create_technical_features(raw_data)
        
        print(f"Data shape: {processed_data.shape}")
        print(f"Date range: {processed_data.index[0]} to {processed_data.index[-1]}")
        
        # Train models
        predictions_history = predictor.train_models(processed_data)
        
        # Make future predictions
        future_predictions = predictor.predict_future(processed_data)
        
        # Display results
        print("\n" + "=" * 60)
        print("🔮 BITCOIN PRICE PREDICTIONS")
        print("=" * 60)
        
        current_price = processed_data['Close'].iloc[-1]
        print(f"Current Bitcoin Price: ${current_price:,.2f}")
        print(f"Prediction Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        for days in [3, 60, 90]:
            pred = future_predictions[days]
            print(f"📅 {days}-Day Prediction:")
            print(f"   Predicted Price: ${pred['predicted_price']:,.2f}")
            print(f"   Price Change: ${pred['change_abs']:+,.2f} ({pred['change_pct']:+.2f}%)")
            print(f"   LSTM Component: ${pred['lstm_price']:,.2f}")
            print(f"   Ensemble Component: ${pred['ensemble_price']:,.2f}")
            
            if pred['change_pct'] > 0:
                print(f"   📈 Bullish outlook (+{pred['change_pct']:.2f}%)")
            else:
                print(f"   📉 Bearish outlook ({pred['change_pct']:.2f}%)")
            print()
        
        # Model performance summary
        print("📊 MODEL PERFORMANCE SUMMARY")
        print("-" * 40)
        for days in [3, 60, 90]:
            metrics = predictions_history[days]['metrics']
            print(f"{days}-day model - R²: {metrics['r2']:.3f}, MAE: ${metrics['mae']:.2f}")
        
        # Plot results
        predictor.plot_predictions(predictions_history, processed_data)
        
        # Data source info
        print("\n" + "📊 DATA SOURCE INFO")
        print("-" * 30)
        if ALPHAVANTAGE_API_KEY or COINAPI_KEY:
            print("✅ Using real market data")
        else:
            print("⚠️  Using sample data for demonstration")
            print("For real predictions with live data:")
            print("1. Get free API key from Alpha Vantage or CoinAPI")
            print("2. Add your API key to the script")
            print("3. Re-run for real-time predictions")
        
        # Risk disclaimer
        print("\n" + "⚠️ " * 20)
        print("IMPORTANT DISCLAIMER:")
        print("This prediction model is for educational and research purposes only.")
        print("Cryptocurrency investments are highly volatile and risky.")
        print("Never invest more than you can afford to lose.")
        print("Always do your own research and consult financial advisors.")
        print("Past performance does not guarantee future results.")
        print("⚠️ " * 20)
        
    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        print("Please check your internet connection and API keys.")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()