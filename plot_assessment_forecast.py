import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

pred = pd.read_csv("submission/pred_matrix.csv")

# Assessment period starts 2025-10-01; each row is one origin date
origin_start = pd.Timestamp("2025-10-01")
n = len(pred)
origins = pd.date_range(origin_start, periods=n, freq="D")

# Build a daily time series: for each calendar day, collect all forecasts
# that cover it and average them (gives a smoothed "consensus" view)
day_cols = [f"day_{h}" for h in range(1, 11)]
records = []
for i, origin in enumerate(origins):
    for h, col in enumerate(day_cols, start=1):
        records.append({"date": origin + pd.Timedelta(days=h), "pred": pred.loc[i, col]})

df = pd.DataFrame(records)
consensus = df.groupby("date")["pred"].mean().reset_index()

# Also build fan chart: for each origin, plot all 10 horizon forecasts
# as a line coloured by horizon
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})

ax = axes[0]

# Fan: shade day-1-5 and day-6-10 uncertainty bands
for i, origin in enumerate(origins):
    dates = [origin + pd.Timedelta(days=h) for h in range(1, 11)]
    vals  = pred.loc[i, day_cols].values
    ax.plot(dates[:5],  vals[:5],  color="#2166ac", alpha=0.06, linewidth=0.6)
    ax.plot(dates[5:],  vals[5:],  color="#d6604d", alpha=0.06, linewidth=0.6)

# Consensus mean
ax.plot(consensus["date"], consensus["pred"], color="black", linewidth=1.8,
        label="Consensus mean (avg over overlapping windows)")

# Shaded bands for h1-5 vs h6-10
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color="#2166ac", linewidth=1.5, label="Individual windows h=1–5"),
    Line2D([0], [0], color="#d6604d", linewidth=1.5, label="Individual windows h=6–10"),
    Line2D([0], [0], color="black",   linewidth=1.8, label="Consensus mean"),
]
ax.legend(handles=legend_elements, fontsize=9, loc="upper right")
ax.set_ylabel("Estimated avoidable deaths")
ax.set_title("NHS EAD Assessment Forecasts — Oct 2025 to Mar 2026", fontsize=12, fontweight="bold")
ax.set_ylim(bottom=0)
ax.grid(axis="y", alpha=0.3)

# Bottom panel: spread (max-min) across overlapping windows per day
spread = df.groupby("date")["pred"].agg(lambda x: x.max() - x.min()).reset_index()
axes[1].fill_between(spread["date"], spread["pred"], alpha=0.5, color="#4dac26")
axes[1].set_ylabel("Forecast spread\n(max − min)")
axes[1].set_ylim(bottom=0)
axes[1].grid(axis="y", alpha=0.3)

ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30, ha="right")

plt.tight_layout()
plt.savefig("submission/assessment_forecast.png", dpi=150, bbox_inches="tight")
print("Saved submission/assessment_forecast.png")
plt.show()
