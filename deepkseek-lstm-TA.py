import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output
from datetime import timedelta

# Fetch and preprocess data with error handling
def fetch_bitcoin_data():
    try:
        data = yf.download("BTC-USD", period="2y", interval="1d")
        if data.empty:
            raise ValueError("No data downloaded from Yahoo Finance")
            
        # Clean columns if MultiIndex exists
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Calculate technical indicators
        data['RSI_14'] = ta.rsi(data['Close'], length=14)
        macd = ta.macd(data['Close'], fast=12, slow=26, signal=9)
        data = pd.concat([data, macd], axis=1)
        data['SMA_50'] = ta.sma(data['Close'], length=50)
        data['SMA_200'] = ta.sma(data['Close'], length=200)
        
        return data.dropna()
    except Exception as e:
        print(f"Data fetch error: {e}")
        return pd.DataFrame()

# Enhanced preprocessing with sequence validation
def preprocess_data(data, lookback=60):
    if data.empty:
        return np.array([]), np.array([]), None
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data[['Close']])
    
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i, 0])
        y.append(scaled_data[i, 0])
        
    return np.array(X), np.array(y), scaler


# Updated model construction
def build_lstm_model(input_shape):
    model = Sequential([
        InputLayer(input_shape=input_shape),  # Explicit input layer
        LSTM(128, return_sequences=True, recurrent_initializer='glorot_uniform'),
        Dropout(0.3),
        LSTM(64, return_sequences=False, recurrent_initializer='glorot_uniform'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# Initialize Dash app
app = dash.Dash(__name__)
app.layout = html.Div([
    html.H1("Bitcoin Price Predictor", 
           style={'textAlign': 'center', 'color': '#2c3e50'}),
    dcc.Graph(id='price-chart', style={'height': '70vh'}),
    html.Div([
        html.Label("Prediction Horizon (days):",
                 style={'marginRight': '10px'}),
        dcc.Input(id='days-ahead', type='number', 
                 value=30, min=1, max=365,
                 style={'width': '80px', 'marginRight': '20px'}),
        html.Label("Lookback Window:",
                 style={'marginRight': '10px'}),
        dcc.Input(id='lookback', type='number', 
                 value=60, min=30, max=200,
                 style={'width': '80px'}),
    ], style={'padding': '20px', 'textAlign': 'center'}),
    html.Button('Generate Forecast', id='predict-button',
              style={'backgroundColor': '#27ae60', 'color': 'white',
                    'padding': '10px 20px'})
])

# ... [previous imports and data fetching functions remain unchanged] ...

@app.callback(
    Output('price-chart', 'figure'),
    Input('predict-button', 'n_clicks'),
    Input('days-ahead', 'value'),
    Input('lookback', 'value')
)
def update_graph(n_clicks, days_ahead, lookback):
    ctx = dash.callback_context
    if not ctx.triggered or n_clicks == 0:
        return go.Figure().update_layout(
            title="Click 'Generate Forecast' to see predictions",
            xaxis_title='Date',
            yaxis_title='Price (USD)',
            template='plotly_white'
        )
    
    data = fetch_bitcoin_data()
    if data.empty:
        return go.Figure().update_layout(
            title="Error: Failed to fetch Bitcoin data"
        )
    
    X, y, scaler = preprocess_data(data, lookback)
    if X.size == 0:
        return go.Figure().update_layout(
            title="Insufficient data for prediction"
        )
    
    # Reshape for LSTM input
    X = X.reshape((X.shape[0], X.shape[1], 1))
    
    # Build and train model
    model = build_lstm_model((X.shape[1], 1))
    model.fit(X, y, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
    
    # Initialize prediction sequence with proper dimensions
    last_sequence = X[-1].reshape(1, lookback, 1)  # Shape: (1, lookback, 1)
    predictions = []
    
    # Generate multi-step forecast
    for _ in range(days_ahead):
        pred = model.predict(last_sequence, verbose=0)[0,0]  # Scalar value
        predictions.append(pred)
        
        # Update sequence with proper dimensional concatenation
        last_sequence = np.concatenate([
            last_sequence[:, 1:, :],  # Remove oldest point: (1, lookback-1, 1)
            np.array([[[pred]]])      # Add new prediction: (1, 1, 1)
        ], axis=1)
    
    # Inverse transform predictions
    predictions = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    )
    
    # ... [rest of plotting code remains unchanged] ...
    
    # Create date range for predictions
    last_date = data.index[-1]
    pred_dates = [last_date + timedelta(days=i) for i in range(1, days_ahead+1)]
    
    # Create interactive plot
    fig = go.Figure()
    
    # Historical price
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['Close'],
        name='Historical Price',
        line=dict(color='#3498db', width=1.5)
    ))
    
    # Predicted price
    fig.add_trace(go.Scatter(
        x=pred_dates,
        y=predictions.flatten(),
        name='LSTM Forecast',
        line=dict(color='#e74c3c', width=2, dash='dot')
    ))
    
    # Technical indicators
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['SMA_50'],
        name='50-day SMA',
        line=dict(color='#2ecc71', width=1)
    ))
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['SMA_200'],
        name='200-day SMA',
        line=dict(color='#f1c40f', width=1)
    ))
    
    fig.update_layout(
        title=f'Bitcoin Price Forecast: Next {days_ahead} Days',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        template='plotly_white',
        hovermode='x unified',
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    
    return fig

if __name__ == '__main__':
    app.run_server(debug=True, port=8051, dev_tools_ui=True)