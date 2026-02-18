import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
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

# Feature engineering and model training
def prepare_data(data):
    data['Days'] = (data['Date'] - data['Date'].min()).dt.days
    X = data[['Days']]
    y = data['Price']
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def predict_future(model, days_ahead):
    future_days = np.arange(days_ahead).reshape(-1, 1)
    future_prices = model.predict(future_days)
    return future_days, future_prices

# Create Dash web app
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Bitcoin Price Prediction", style={'textAlign': 'center'}),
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

    # Fetch and prepare data
    data = fetch_bitcoin_data()
    X_train, X_test, y_train, y_test = prepare_data(data)

    # Train model
    model = train_model(X_train, y_train)

    # Predict future prices
    future_days, future_prices = predict_future(model, days_ahead)
    future_dates = pd.date_range(start=data['Date'].max(), periods=days_ahead + 1, freq='D')[1:]

    # Create plot
    fig = px.line(data, x='Date', y='Price', title='Bitcoin Price Prediction')
    fig.add_scatter(x=future_dates, y=future_prices, mode='lines', name='Predicted Price')
    return fig

if __name__ == '__main__':
    app.run_server(debug=True)