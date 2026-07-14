"""
plot_residuals.py
Plots actual vs forecast EAD and residuals for the validate-mode run
(origins Oct 2024 – Sep 2025, one-step-ahead, h=1).

Shows all 10 horizons collapsed into (target_date, actual, predicted)
by taking each window's h=1 prediction (closest-horizon, most accurate).
Second panel shows rolling-7-day mean residual to surface multi-day bias episodes.
"""

import pandas as pd
import numpy as np
from plotnine import (
    ggplot, aes, geom_line, geom_ribbon, geom_hline, geom_point,
    facet_wrap, scale_x_date, scale_color_manual, scale_fill_manual,
    labs, theme_bw, theme, element_text, element_blank,
)

# ---------------------------------------------------------------------------
# 1. Load predictions
# The validate-mode run has 365 rows, origins 2024-10-01 → 2025-09-30.
# forecast_id=1 → origin=2024-10-01, day_1 predicts 2024-10-02.
# ---------------------------------------------------------------------------
pred = pd.read_csv("submission/pred_matrix.csv")
n_origins = len(pred)

ORIGIN_START = pd.Timestamp("2024-10-01")
origin_dates = pd.date_range(ORIGIN_START, periods=n_origins, freq="D")

# For horizon h, target_date = origin + h days
horizon_frames = []
for h in range(1, 11):
    col = f"day_{h}"
    target_dates = origin_dates + pd.Timedelta(days=h)
    horizon_frames.append(pd.DataFrame({
        "target_date": target_dates,
        "horizon":     h,
        "predicted":   pred[col].values,
    }))
long = pd.concat(horizon_frames, ignore_index=True)

# ---------------------------------------------------------------------------
# 2. Load actual EAD from the development dataset
# ---------------------------------------------------------------------------
raw = pd.read_csv("data/turingAI_forecasting_challenge_dataset.csv", low_memory=False)
raw["dt"]   = pd.to_datetime(raw["dt"], format="mixed", errors="coerce", utc=True).dt.tz_convert(None)
raw["date"] = raw["dt"].dt.normalize()
sod = raw["dt"].dt.hour * 3600 + raw["dt"].dt.minute * 60 + raw["dt"].dt.second
raw["midday_day"] = pd.to_datetime(
    np.where(sod <= 43200, raw["date"], raw["date"] + pd.Timedelta(days=1))
).normalize()

actuals = (
    raw[(raw["metric_name"] == "estimated_avoidable_deaths") & (raw["value"] != -9999)]
    .groupby("midday_day", as_index=False)["value"]
    .mean()
    .rename(columns={"midday_day": "date", "value": "actual"})
)
actuals["date"] = pd.to_datetime(actuals["date"]).dt.normalize()

# ---------------------------------------------------------------------------
# 3. Merge and compute residuals
# ---------------------------------------------------------------------------
long = long.merge(actuals.rename(columns={"date": "target_date"}),
                  on="target_date", how="left")
long["residual"] = long["actual"] - long["predicted"]

# Focus on h=1 for the primary series (most accurate, fewest NaN actuals)
h1 = long[long["horizon"] == 1].copy().sort_values("target_date")

# 7-day rolling mean of residual to highlight persistent bias
h1["resid_roll7"] = h1["residual"].rolling(7, center=True, min_periods=4).mean()

# Identify sustained under-prediction: rolling mean resid < -0.3 for ≥4 consecutive days
threshold = -0.3
h1["crisis_flag"] = h1["resid_roll7"] < threshold

# ---------------------------------------------------------------------------
# 4. Reshape for faceted plot
# ---------------------------------------------------------------------------
# Panel A: actual + predicted
panel_a = pd.melt(
    h1[["target_date", "actual", "predicted"]],
    id_vars="target_date",
    value_vars=["actual", "predicted"],
    var_name="series",
    value_name="ead",
)
panel_a["panel"] = "EAD (actual vs 1-day-ahead forecast)"
panel_a["series"] = panel_a["series"].map({"actual": "Actual", "predicted": "Forecast (h=1)"})

# Panel B: raw residual + smoothed
panel_b_raw  = h1[["target_date", "residual"]].copy()
panel_b_raw["series"] = "Daily residual"
panel_b_raw["ead"]    = panel_b_raw["residual"]
panel_b_raw["panel"]  = "Residual (actual − forecast)"

panel_b_smooth = h1[["target_date", "resid_roll7"]].copy()
panel_b_smooth["series"] = "7-day rolling mean"
panel_b_smooth["ead"]    = panel_b_smooth["resid_roll7"]
panel_b_smooth["panel"]  = "Residual (actual − forecast)"

panel_b = pd.concat([panel_b_raw, panel_b_smooth], ignore_index=True)

# Combined
df_plot = pd.concat(
    [panel_a[["target_date", "panel", "series", "ead"]],
     panel_b[["target_date", "panel", "series", "ead"]]],
    ignore_index=True,
)

panel_order = ["EAD (actual vs 1-day-ahead forecast)", "Residual (actual − forecast)"]
df_plot["panel"] = pd.Categorical(df_plot["panel"], categories=panel_order)

# Colour map
color_map = {
    "Actual":              "#222222",
    "Forecast (h=1)":      "#e6550d",
    "Daily residual":      "#aaaaaa",
    "7-day rolling mean":  "#2166ac",
}
size_map = {
    "Actual":             0.6,
    "Forecast (h=1)":     0.6,
    "Daily residual":     0.3,
    "7-day rolling mean": 0.9,
}

# Separate alpha: thin series lighter
alpha_map = {
    "Actual":             0.9,
    "Forecast (h=1)":     0.85,
    "Daily residual":     0.4,
    "7-day rolling mean": 1.0,
}

p = (
    ggplot(df_plot, aes(x="target_date", y="ead", color="series", size="series", alpha="series"))
    + geom_line()
    + geom_hline(yintercept=0, linetype="dashed", color="#555555", size=0.4)
    + facet_wrap("~panel", ncol=1, scales="free_y")
    + scale_x_date(date_breaks="2 months", date_labels="%b %Y")
    + scale_color_manual(values=color_map)
    + labs(
        title="EAD: actual vs 1-day-ahead forecast  (validate period, Oct 2024 – Sep 2025)",
        x=None,
        y=None,
        color=None,
        size=None,
        alpha=None,
    )
    + theme_bw()
    + theme(
        figure_size=(16, 8),
        strip_text=element_text(size=10, face="bold"),
        axis_text_x=element_text(rotation=30, hjust=1),
        subplots_adjust={"hspace": 0.35},
        legend_position="bottom",
    )
)

p.save("Plots/ead_residuals.png", dpi=150)
print("Saved Plots/ead_residuals.png")

# ---------------------------------------------------------------------------
# 5. Summary: find sustained under-prediction episodes
# ---------------------------------------------------------------------------
print("\n--- Sustained under-prediction episodes (7-day rolling mean residual < -0.3) ---")
h1["episode"] = (h1["crisis_flag"] != h1["crisis_flag"].shift()).cumsum()
episodes = (
    h1[h1["crisis_flag"]]
    .groupby("episode")
    .agg(start=("target_date", "min"),
         end=("target_date", "max"),
         mean_resid=("residual", "mean"),
         max_actual=("actual", "max"))
    .reset_index(drop=True)
)
episodes["days"] = (episodes["end"] - episodes["start"]).dt.days + 1
episodes = episodes[episodes["days"] >= 4].sort_values("mean_resid")
print(episodes[["start", "end", "days", "mean_resid", "max_actual"]].to_string(index=False))
