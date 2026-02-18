#!/usr/bin/env python3
# btc_price_volume_rsi_macd_3d.py
# -------------------------------------------
import requests, time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from datetime import datetime, timezone

# ── 1) Download six months of daily BTC data ────────────────────────────
API_URL = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 180,                                   # ~6 months
    # Lock the end-date so the plot is reproducible even if you run later:
    "toTs": int(datetime(2025, 6, 12, tzinfo=timezone.utc).timestamp()),
    "extraParams": "btc_3d_plot"
}

r = requests.get(API_URL, params=params, timeout=30)
payload = r.json()
if payload["Response"] != "Success":
    raise SystemExit(f"🛑 CryptoCompare API error: {payload.get('Message', 'unknown')}")

raw = pd.DataFrame(payload["Data"]["Data"])
raw["Date"] = pd.to_datetime(raw["time"], unit="s", utc=True)
raw = (raw
       .set_index("Date")
       .rename(columns={"close": "Close",
                        "volumeto": "Volume"}))[["Close", "Volume"]]

# ── 2) Calculate RSI (14-day) and MACD (12/26-9) ────────────────────────
delta = raw["Close"].diff()
gain  = delta.clip(lower=0)
loss  = -delta.clip(upper=0)

roll_up   = gain.ewm(alpha=1/14, adjust=False).mean()
roll_down = loss.ewm(alpha=1/14, adjust=False).mean()
rs        = roll_up / roll_down
raw["RSI"] = 100 - (100 / (1 + rs))

ema12          = raw["Close"].ewm(span=12, adjust=False).mean()
ema26          = raw["Close"].ewm(span=26, adjust=False).mean()
raw["MACD"]    = ema12 - ema26
raw["MACD_hist"] = raw["MACD"] - raw["MACD"].ewm(span=9, adjust=False).mean()

# ── 3) Drop rows with NaNs in any plotted column ────────────────────────
clean = raw.dropna(subset=["Close", "Volume", "RSI", "MACD_hist"])

# ── 4) Keep the exact 30-day window (13 May – 12 Jun 2025) ──────────────
plot_df = clean.loc["2025-05-13":"2025-06-12"]

if plot_df.empty:
    raise SystemExit("🛑 No rows in the requested 30-day window.")

# ── 5) mesh-net surface constrained to the dots ────────────────────────
import matplotlib.tri as mtri
import matplotlib.colors as mcolors
import numpy as np

fig = plt.figure(figsize=(11, 8))
ax  = fig.add_subplot(111, projection="3d")

x = plot_df["Close"].to_numpy()
y = plot_df["Volume"].to_numpy()
z = plot_df["RSI"].to_numpy()
c = plot_df["MACD_hist"].to_numpy()

# 1)  Delaunay triangulation on (x, y)
tri = mtri.Triangulation(x, y)

# 2)  Mask triangles that are too skinny OR have edges that are "huge"
analyser = mtri.TriAnalyzer(tri)
flat_mask = analyser.get_flat_tri_mask(min_circle_ratio=0.2)   # drop skinny

# extra mask: big triangles (edge length > 85 percentile)
tri_pts = tri.triangles
edges = np.stack([
    np.linalg.norm(np.column_stack((x[tri_pts[:, 0]], y[tri_pts[:, 0]])) -
                   np.column_stack((x[tri_pts[:, 1]], y[tri_pts[:, 1]])), axis=1),
    np.linalg.norm(np.column_stack((x[tri_pts[:, 1]], y[tri_pts[:, 1]])) -
                   np.column_stack((x[tri_pts[:, 2]], y[tri_pts[:, 2]])), axis=1),
    np.linalg.norm(np.column_stack((x[tri_pts[:, 2]], y[tri_pts[:, 2]])) -
                   np.column_stack((x[tri_pts[:, 0]], y[tri_pts[:, 0]])), axis=1)
], axis=1)

max_edge = edges.max(axis=1)
edge_thresh = np.percentile(max_edge, 85)
huge_mask = max_edge > edge_thresh

# combine the two masks
mask = flat_mask | huge_mask
tri.set_mask(mask)

# 3)  Normalise colours so 0 = white midpoint
norm = mcolors.TwoSlopeNorm(vmin=c.min(), vcenter=0, vmax=c.max())

# 4)  Plot the colour-filled net
surf = ax.plot_trisurf(
    tri, z,
    cmap=cm.coolwarm,
    norm=norm,
    linewidth=0.4,           # visible mesh lines
    edgecolor="black",
    antialiased=True,
    shade=False,
    alpha=0.95,
)

# 5)  Raw dots for reference (tiny)
ax.scatter(x, y, z, color="k", s=12, depthshade=False)

# axes & colour-bar
ax.set_xlabel("BTC Close Price (USD)")
ax.set_ylabel("Daily Volume (USD)")
ax.set_zlabel("RSI (14-day)")
ax.set_title("BTC Price × Volume × RSI\n13 May → 12 Jun 2025")

cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12)
cbar.set_label("MACD Histogram")

plt.tight_layout()
plt.show()
