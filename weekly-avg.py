import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import mplcyberpunk  # For the neon, cyberpunk effects

from datetime import datetime, timedelta

# 1. Define the Date Range for the Last 10 Weeks
end_date = datetime.today()
start_date = end_date - timedelta(weeks=52)

# 2. Download Daily Bitcoin Price Data (BTC-USD)
btc_data = yf.download("BTC-USD", start=start_date, end=end_date)

# Ensure the DataFrame index is in datetime format
btc_data.index = pd.to_datetime(btc_data.index)

# 3. Compute the Weekly Average of the 'Close' Prices
weekly_avg = btc_data['Close'].resample('W').mean()

# 4. Create a Cyberpunk-Themed Chart
# Use the "cyberpunk" style provided by mplcyberpunk
plt.style.use("cyberpunk")

# Set up the figure and axis
fig, ax = plt.subplots(figsize=(12, 6))

# Plot the weekly average prices with neon-like styling
ax.plot(
    weekly_avg.index,
    weekly_avg,
    color='#0ff',          # Neon cyan
    linewidth=3,
    marker='o',
    markersize=8,
    label='Weekly Avg Price'
)

# Set a title and labels with bright colors
ax.set_title('Weekly Average Bitcoin Prices (Last 52 Weeks)', fontsize=18, color='#fff')
ax.set_xlabel('Date', fontsize=14, color='#fff')
ax.set_ylabel('Price (USD)', fontsize=14, color='#fff')

# Customize tick colors to match the theme
ax.tick_params(axis='x', colors='#fff')
ax.tick_params(axis='y', colors='#fff')

# Add a legend with a dark background and neon edge
legend = ax.legend(facecolor='black', edgecolor='#0ff', fontsize=12)
for text in legend.get_texts():
    text.set_color('#0ff')

# Add a neon-styled grid
ax.grid(True, color='#0ff', linestyle='--', linewidth=0.5)

# Add glow effects using mplcyberpunk
mplcyberpunk.add_glow_effects(ax)

# Adjust layout and display the plot
plt.tight_layout()
plt.show()
