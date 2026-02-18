import numpy as np
import mpmath as mp
import plotly.graph_objects as go

# Define the region in the complex plane
re_vals = np.linspace(-4, 4, 41)          # Re(s) range
im_vals = np.linspace(-30, 30, 81)        # Im(s) range

# Compute |ζ(s)| on the grid
Z = np.empty((len(im_vals), len(re_vals)))
for i, im in enumerate(im_vals):
    for j, re in enumerate(re_vals):
        try:
            Z[i, j] = abs(mp.zeta(re + 1j * im))
        except ValueError:                # Handle the pole at s = 1
            Z[i, j] = np.nan

# Create meshgrid for plotting
X, Y = np.meshgrid(re_vals, im_vals)

# Build the interactive 3D surface plot
fig = go.Figure(
    data=[
        go.Surface(
            x=X,
            y=Y,
            z=Z
        )
    ]
)

fig.update_layout(
    title="Interactive 3D Surface of |ζ(s)| (Riemann Zeta Function)",
    scene=dict(
        xaxis_title='Re(s)',
        yaxis_title='Im(s)',
        zaxis_title='|ζ(s)|'
    ),
    autosize=False,
    width=800,
    height=600
)

fig.show()
