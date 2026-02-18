import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import plotly.express as px
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# Fetch Bitcoin data from Yahoo Finance
def fetch_bitcoin_data():
    data = yf.download("BTC-USD", period="2y", interval="1d")
    data = data[['Close']].reset_index()
    data.columns = ['Date', 'Price']
    return data

# Train ARIMA model and make predictions
def train_arima(data, days_ahead):
    # Fit ARIMA model
    model = ARIMA(data['Price'], order=(5, 1, 0))  # (p, d, q) parameters
    model_fit = model.fit()
    
    # Forecast future prices
    forecast = model_fit.forecast(steps=days_ahead)
    return forecast

# Create Dash web app
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Bitcoin Price Prediction with ARIMA", style={'textAlign': 'center'}),
    dcc.Graph(id='price-graph'),
    html.Label("Enter number of days to predict:"),
    dcc.Input(id='days-ahead', type='number', value=30),
    html.Button('Predict', id='predict-button', n_clicks=0)
])

@app.callback(
    Output('price-graph', 'figure'),
    Input('predict-button', 'n_clicks'),
    Input('days-ahead', 'value')
)
def update_graph(n_clicks, days_ahead):
    if n_clicks == 0:
        return {}

    # Fetch data
    data = fetch_bitcoin_data()

    # Train ARIMA model and predict
    forecast = train_arima(data, days_ahead)
    future_dates = pd.date_range(start=data['Date'].max(), periods=days_ahead + 1, freq='D')[1:]

    # Create plot
    fig = px.line(data, x='Date', y='Price', title='Bitcoin Price Prediction with ARIMA')
    fig.add_scatter(x=future_dates, y=forecast, mode='lines', name='Predicted Price')
    return fig

if __name__ == '__main__':
    app.run_server(debug=True)