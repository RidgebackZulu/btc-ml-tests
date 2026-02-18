import pandas as pd
import numpy as np
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer, Baseline
from pytorch_forecasting.losses import QuantileLoss
from pytorch_forecasting.data import GroupNormalizer
from pytorch_lightning import Trainer
import torch

# ---- 1. LOAD YOUR BITCOIN DATA HERE ----
# For demo, generate fake data. Replace this with real CSV/JSON/DB load
# Must contain columns: 'time_idx', 'price', 'series'
N = 500  # number of days
df = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=N),
    "price": np.cumsum(np.random.randn(N)) + 30000,
})
df["time_idx"] = np.arange(N)
df["series"] = 0  # TFT expects a 'series' column (e.g., for multi time series)

# ---- 2. CREATE TRAIN & VALIDATION SETS ----
max_encoder_length = 60
max_prediction_length = 30

training_cutoff = df["time_idx"].max() - max_prediction_length
training = TimeSeriesDataSet(
    df[df.time_idx <= training_cutoff],
    time_idx="time_idx",
    target="price",
    group_ids=["series"],
    max_encoder_length=max_encoder_length,
    max_prediction_length=max_prediction_length,
    time_varying_known_reals=["time_idx"],
    time_varying_unknown_reals=["price"],
    target_normalizer=GroupNormalizer(groups=["series"]),
)

validation = TimeSeriesDataSet.from_dataset(
    training, df, predict=True, stop_randomization=True
)
batch_size = 64
train_dataloader = training.to_dataloader(train=True, batch_size=batch_size)
val_dataloader = validation.to_dataloader(train=False, batch_size=batch_size)

# ---- 3. MODEL DEFINITION ----
tft = TemporalFusionTransformer.from_dataset(
    training,
    learning_rate=0.03,
    hidden_size=16,
    attention_head_size=1,
    dropout=0.1,
    hidden_continuous_size=8,
    output_size=7,  # For quantile regression (default quantiles)
    loss=QuantileLoss(),

    log_interval=10,
    reduce_on_plateau_patience=4,
)

# ---- 4. TRAIN ----
trainer = Trainer(
    max_epochs=15,
    accelerator="auto",
    enable_checkpointing=True,
    logger=False,
    enable_model_summary=True,
)

trainer.fit(
    tft,
    train_dataloaders=train_dataloader,
    val_dataloaders=val_dataloader,
)

# ---- 5. FORECAST NEXT 30 DAYS ----
raw_predictions, x = tft.predict(val_dataloader, mode="raw", return_x=True)

# The most recent forecast (next 30 days from last date in your data)
import matplotlib.pyplot as plt

for idx in range(1):  # just show the last batch
    actuals = x["decoder_target"][idx].detach().cpu().numpy()
    predicted = raw_predictions["prediction"][idx].detach().cpu().numpy()[:, 0]  # median quantile

    plt.plot(range(len(actuals)), actuals, label="Actual")
    plt.plot(range(len(predicted)), predicted, label="Prediction")
    plt.title("Bitcoin Price: Next 30 Days Prediction")
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.legend()
    plt.show()
