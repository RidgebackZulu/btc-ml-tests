import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
import numpy as np

# Load the weekly Bitcoin prices from CSV
df = pd.read_csv('BTC-weekly-prices.csv', index_col='date', parse_dates=True)

# Compute weekly gains (price difference from previous week)
df['gain'] = df['price'].diff()

# Filter for events where gain >= $2000 (lowest threshold)
min_thresh = 2000
events = df[df['gain'] >= min_thresh].copy()
events['date_numeric'] = events.index.map(pd.Timestamp.toordinal)  # Convert dates to numeric for regression

print(f"Found {len(events)} events with weekly gains >= ${min_thresh:,}:")
print(events[['gain']])

# Define thresholds
thresholds = [2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000]

# Compute slopes, intercepts, R², and p-values for each threshold
slopes = {}
intercepts = {}
r2s = {}
p_values = {}
for thresh in thresholds:
    events_th = events[events['gain'] >= thresh]
    if len(events_th) < 2:
        slopes[thresh] = np.nan
        continue
    slope, intercept, r_value, p_value, std_err = linregress(events_th['date_numeric'], events_th['gain'])
    slopes[thresh] = slope
    intercepts[thresh] = intercept
    r2s[thresh] = r_value ** 2
    p_values[thresh] = p_value

# Print analysis for each threshold
print("\nAcceleration/Deceleration Analysis:")
for thresh in thresholds:
    if np.isnan(slopes[thresh]):
        print(f">=${thresh:,}: Insufficient data")
    else:
        print(f">=${thresh:,}: Trend slope: {slopes[thresh]:.2f} (positive = acceleration, negative = deceleration)")
        print(f"  R-squared: {r2s[thresh]:.4f}")
        print(f"  P-value: {p_values[thresh]:.4f} (lower indicates stronger trend)")

# Plot the trend lines for each threshold (no scatter dots)
fig, ax = plt.subplots(figsize=(14, 8))

# Plot trend line for each threshold (only if sufficient data)
colors = plt.cm.tab10(np.linspace(0, 1, len(thresholds)))  # Distinct colors for lines
color_idx = 0
for thresh in thresholds:
    if np.isnan(slopes[thresh]):
        continue
    events_th = events[events['gain'] >= thresh]
    dn = events_th['date_numeric']
    line_y = intercepts[thresh] + slopes[thresh] * dn
    ax.plot(events_th.index, line_y, '--', color=colors[color_idx], 
            label=f'>=${thresh:,} (slope={slopes[thresh]:.2f})')
    
    # Label each line directly on the chart (at the last point)
    last_idx = events_th.index[-1]
    last_y = line_y[-1]
    ax.text(last_idx, last_y, f'>=${thresh:,}', fontsize=9, ha='left', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[color_idx], alpha=0.7))
    
    color_idx += 1

# Add table with slope data
table_data = []
for thresh in thresholds:
    slope_str = f"{slopes[thresh]:.2f}" if not np.isnan(slopes[thresh]) else "N/A"
    table_data.append([f"${thresh:,}", slope_str])

col_labels = ['Threshold', 'Slope']
the_table = ax.table(cellText=table_data, colLabels=col_labels, 
                     loc='upper right', bbox=[0.65, 0.75, 0.25, 0.2])
the_table.auto_set_font_size(False)
the_table.set_fontsize(9)
the_table.scale(1.2, 1.5)

ax.set_xlabel('Date')
ax.set_ylabel('Weekly Gain ($)')
ax.set_title('Bitcoin Weekly Gains Threshold Trend Lines')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('BTC-threshold-events.png')
plt.show()

def plot_event_counts(events, thresholds):
    """Function to display a bar chart showing the total number of price gain events per threshold."""
    counts = [len(events[events['gain'] >= thresh]) for thresh in thresholds]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(thresholds)), counts, color='skyblue', edgecolor='navy')
    plt.xlabel('Threshold ($)')
    plt.ylabel('Number of Events')
    plt.title('Total Number of Weekly Gain Events per Threshold')
    plt.xticks(range(len(thresholds)), [f'>=${t:,}' for t in thresholds], rotation=45)
    
    # Add count labels on top of each bar
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                 str(count), ha='center', va='bottom')
    
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('BTC-event-counts.png')
    plt.show()
    print("\nEvent counts chart saved as 'BTC-event-counts.png'")

# Call the function to display the counts chart
plot_event_counts(events, thresholds)

print("\nChart saved as 'BTC-threshold-events.png'")