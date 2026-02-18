import yfinance as yf
import pandas as pd
from prophet import Prophet
import plotly.express as px
import dash
from dash import dcc, html
from dash.dependencies import Input, Output

# Fetch Bitcoin data from Yahoo Finance
def fetch_bitcoin_data():
    data = yf.download("BTC-USD", period="2y", interval="1d")
    data = data[['Close']].reset_index()
    data.columns = ['ds', 'y']  # Prophet requires columns 'ds' (date) and 'y' (value)
    return data

# Train Prophet model and make predictions
def train_prophet(data, days_ahead):
    # Initialize and fit Prophet model
    model = Prophet()
    model.fit(data)
    
    # Create future dataframe
    future = model.make_future_dataframe(periods=days_ahead)
    
    # Make predictions
    forecast = model.predict(future)
    return forecast

# Create Dash web app
app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("Bitcoin Price Prediction with Prophet", style={'textAlign': 'center'}),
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

    # Train Prophet model and predict
    forecast = train_prophet(data, days_ahead)

    # Create plot
    fig = px.line(forecast, x='ds', y='yhat', title='Bitcoin Price Prediction with Prophet')
    fig.add_scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', name='Lower Bound', line=dict(color='gray'))
    fig.add_scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', name='Upper Bound', line=dict(color='gray'))
    fig.add_scatter(x=data['ds'], y=data['y'], mode='lines', name='Historical Price', line=dict(color='blue'))
    return fig

if __name__ == '__main__':
    app.run_server(debug=True)