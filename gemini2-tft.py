import yfinance as yf
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_lightning import Trainer
import pytorch_lightning as pl
import torch
import plotly.express as px
import streamlit as st
import datetime
import os  # Import the 'os' module

# --- Configuration ---
MODEL_NAME = "btc_tft_model"  # Name for saving and loading the model
OUTPUT_DIR = "saved_models" # Directory to save the model
FORECAST_HORIZON = 90  # Maximum forecast horizon
HISTORICAL_DAYS = 365
TRAIN_TEST_SPLIT = 0.2 # Fraction of data to use for testing

# --- Data Loading and Preparation ---
@st.cache_data # Cache the data loading for faster re-runs
def load_bitcoin_data(historical_days=365):
    """Loads the last historical_days of Bitcoin data from Yahoo Finance."""
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=historical_days)
    data = yf.download("BTC-USD", start=start_date, end=end_date)
    data = data.reset_index() # Make 'Date' a regular column
    data["time_idx"] = range(len(data))
    data["coin"] = "BTC"  # Add a coin identifier (important for TFT if used with multiple time series)
    data["date"] = pd.to_datetime(data["Date"])  # Ensure date is datetime

    print("Data Head AFTER load_bitcoin_data (inside function):") # Debugging
    print(data.head()) # Debugging
    print("Columns AFTER load_bitcoin_data (inside function):", data.columns) # Debugging

    return data

def prepare_data(data, max_prediction_length=FORECAST_HORIZON, max_encoder_length=30, train_test_split=TRAIN_TEST_SPLIT):
    """Prepares the data for the TemporalFusionTransformer."""
    print("Data Columns at start of prepare_data():", data.columns) # Debugging - print columns at start of prepare_data
    print("Data Head at start of prepare_data():") # Debugging
    print(data.head()) # Debugging - print head at start of prepare_data

    # --- Access 'time_idx' BEFORE resetting columns ---
    time_idx_col_name = ('time_idx', '') # Correct MultiIndex column name for 'time_idx'
    training_cutoff = data[time_idx_col_name].max() - int(len(data) * train_test_split) # Use correct MultiIndex name

    # Convert 'Close' to float if it's not already
    close_col_name = ('Close', 'BTC-USD') # Correct MultiIndex column name for 'Close'
    data[close_col_name] = data[close_col_name].astype(float) # Use correct MultiIndex name


    # --- Force Simple Index for Columns ---
    # Ensure columns index is a RangeIndex, not MultiIndex
    data.columns = pd.RangeIndex(len(data.columns))
    print("Columns Index Type BEFORE TimeSeriesDataSet:", type(data.columns)) # Debugging output

    # --- Force Simple Index for Rows (as before, but ensure it's still there) ---
    data = data.copy()  # Create a copy to avoid modifying the original DataFrame
    data.index = pd.RangeIndex(len(data.index)) # Reset row index to RangeIndex

    print("Data Head BEFORE TimeSeriesDataSet:") # Debugging
    print(data.head()) # Debugging - print head of DataFrame

    # ---  Use INTEGER column indices for TimeSeriesDataSet ---
    time_idx_col_index = 6 # Assuming 'time_idx' becomes column at index 6 after resetting (verify this if needed)
    target_col_index = 1 # Assuming 'Close' becomes column at index 1 after resetting (verify)
    coin_col_index = 7 # Assuming 'coin' becomes column at index 7
    open_col_index = 4 # Assuming 'Open' becomes column at index 4
    high_col_index = 2 # Assuming 'High' becomes column at index 2
    low_col_index = 3 # Assuming 'Low' becomes column at index 3
    volume_col_index = 5 # Assuming 'Volume' becomes column at index 5

    # --- DEBUGGING: Print data.columns just BEFORE TimeSeriesDataSet ---
    print("\n --- Data Columns IMMEDIATELY BEFORE TimeSeriesDataSet ---")
    print(data.columns)
    print(" --- End Data Columns --- \n")


    training = TimeSeriesDataSet(
        data[lambda x: x[time_idx_col_index] <= training_cutoff], # Use INTEGER index for 'time_idx'
        time_idx=time_idx_col_index, # Use INTEGER index
        target=target_col_index, # Use INTEGER index
        categorical_encoders={coin_col_index: None}, # Use INTEGER index
        group_ids=[coin_col_index], # Use INTEGER index
        min_encoder_length=max_encoder_length // 2,  # keep at least half of max_encoder_length for predictions
        max_encoder_length=max_encoder_length,
        min_prediction_length=1,
        max_prediction_length=max_prediction_length,
        time_varying_known_reals=[time_idx_col_index], # Use INTEGER index
        time_varying_unknown_reals=[open_col_index, high_col_index, low_col_index, target_col_index, volume_col_index],  # Use INTEGER indices
        add_relative_time_idx=True,  # Add relative time index
        add_target_scales=True, # Scale target
        add_encoder_length=True,
        target_normalizer=None # explicitly disable target normalization
    )

    validation = TimeSeriesDataSet.from_dataset(training, data, predict=True, stop_randomization=True)
    train_dataloader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_dataloader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)
    return training, train_dataloader, val_dataloader

# --- Model Training ---
def train_model(training, train_dataloader, val_dataloader, model_name=MODEL_NAME, output_dir=OUTPUT_DIR):
    """Trains the TemporalFusionTransformer model."""
    # Check if the model already exists
    model_path = os.path.join(output_dir, model_name)
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        tft = TemporalFusionTransformer.load_from_checkpoint(model_path + "/model.ckpt")
    else:
        print("Training a new model...")
        # Ensure the output directory exists
        os.makedirs(output_dir, exist_ok=True)

        pl.seed_everything(42)  # for reproducibility
        trainer = Trainer(
            max_epochs=10,  # Adjust as needed
            gradient_clip_val=0.1,
            accelerator="auto",  # Use GPU if available
            default_root_dir=output_dir,
            callbacks=[pl.callbacks.EarlyStopping(monitor="val_loss", patience=3)],
            enable_checkpointing=True,
        )

        tft = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=0.03,
            hidden_size=16,  # Tune
            attention_head_size=1, # Tune
            dropout=0.1, # Tune
            loss=QuantileLoss(),
            optimizer="RAdam"
        )

        trainer.fit(
            tft,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        # Save the trained model
        trainer.save_checkpoint(model_path + "/model.ckpt")
        print(f"Model saved to {model_path}")
    return tft

# --- Prediction and Plotting ---
def predict_and_plot(tft, data, training, prediction_length=30):
    """Predicts future prices and creates an interactive plot."""

    # 1. Ensure 'date' is not already IN the index
    # Create a copy to avoid modifying the original DataFrame
    data = data.copy()

    data = data.reset_index(drop=True)  # Resets index to default integer index.  `drop=True` discards the old index.
    data = data.set_index('date')

    # 2. Ensure the index is a DatetimeIndex
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index)

    future = training.predict(tft, data, return_x=True)
    predictions = tft.predict(val_dataloader, return_x=True)
    raw_predictions, x = tft.predict(val_dataloader, mode="raw", return_x=True)
    interpretation = tft.interpret_output(raw_predictions, reduction="sum")
    best_tft = tft

    # Get the last time index in the dataset
    last_time_idx = data["time_idx"].max()

    # Create a DataFrame for the future dates
    future_dates = pd.date_range(start=data.index[-1] + datetime.timedelta(days=1), periods=prediction_length)  # Use data.index[-1]
    future_df = pd.DataFrame({"date": future_dates, "coin": "BTC"})
    future_df["time_idx"] = range(last_time_idx + 1, last_time_idx + 1 + prediction_length)
    future_df = future_df.set_index("date")
    future_df["Close"] = 0  # Placeholder

    # Extract the actual predictions
    predicted_quantiles = tft.predict(data, return_x=True, trainer=None)
    predicted_values = predicted_quantiles.detach().cpu().numpy()

    # Create dataframe with predicted values
    predictions_df = pd.DataFrame(predicted_values)
    predictions_df.columns = [f'q_{i/100:.2f}' for i in range(10, 100, 10)]

    # Get mean predictions and store in `future_df`
    future_df['Close'] = predictions_df['q_0.50'].values[-prediction_length:]

    # Extract lower and upper quantiles for confidence intervals (e.g., 90% CI)
    lower_quantile = 'q_0.05'
    upper_quantile = 'q_0.95'

    # Extract predicted quantiles
    lower_values = predictions_df[lower_quantile].values[-prediction_length:]
    upper_values = predictions_df[upper_quantile].values[-prediction_length:]

    # Create separate columns for upper and lower bounds in `future_df`
    future_df['lower'] = lower_values
    future_df['upper'] = future_values

    # Combine historical and predicted data for plotting
    historical_data = data[["Close"]].copy() # Avoid SettingWithCopyWarning

    combined_data = pd.concat([historical_data, future_df[["Close", "lower", "upper"]]]) #Concatenate both frames

    # Create the plot using Plotly
    fig = px.line(combined_data, x=combined_data.index, y="Close", title="Bitcoin Price Prediction", labels={"Close": "Price (USD)"})
    fig.add_trace(px.line(combined_data, x=combined_data.index, y="lower").data[0])
    fig.add_trace(px.line(combined_data, x=combined_data.index, y="upper").data[0])

    fig.update_traces(selector=dict(name="Close"), name="Mean Prediction", line=dict(color='blue'))
    fig.update_traces(selector=dict(name="lower"), name="Lower Quantile", line=dict(color='lightgray'))
    fig.update_traces(selector=dict(name="upper"), name="Upper Quantile", line=dict(color='lightgray'))

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        legend_title="Legend",
        hovermode="x unified"
    )
    return fig

# --- Streamlit App ---
def main():
    st.title("Bitcoin Price Prediction with Temporal Fusion Transformer")

    # Sidebar for forecast horizon selection
    forecast_horizon = st.sidebar.slider("Forecast Horizon (Days)", 30, 90, 60)

    # Load data
    data = load_bitcoin_data(historical_days=HISTORICAL_DAYS)
    print("Data Head AFTER load_bitcoin_data in main():") # Debugging in main()
    print(data.head()) # Debugging in main()
    print("Columns AFTER load_bitcoin_data in main():", data.columns) # Debugging in main()


    # Prepare data
    training, train_dataloader, val_dataloader = prepare_data(data)

    # Train or load the model
    tft = train_model(training, train_dataloader, val_dataloader)

    # Generate predictions and plot
    fig = predict_and_plot(tft, data, training, prediction_length=forecast_horizon)

    # Display the plot in Streamlit
    st.plotly_chart(fig, use_container_width=True)

    st.write("Disclaimer: This is a demonstration and should not be used for investment decisions.")

if __name__ == "__main__":
    main()