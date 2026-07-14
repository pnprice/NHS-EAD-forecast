"""
plot_crisis_indicators.py
Zoomed view of Dec 2024 – Apr 2025 showing EAD, residuals, and leading
operational pressure indicators around the Mar 2–10 under-prediction episode.
"""

import pandas as pd
import numpy as np
from plotnine import (
    ggplot, aes, geom_line, geom_rect, geom_hline,
    facet_wrap, scale_x_date, scale_color_manual,
    labs, theme_bw, theme, element_text, annotate,
)

WINDOW_START = pd.Timestamp("2024-11-01")
WINDOW_END   = pd.Timestamp("2025-03-15")
# Under-prediction episode: model misses the Feb EAD spike
CRISIS_START = pd.Timestamp("2025-02-15")
CRISIS_END   = pd.Timestamp("2025-02-19")

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------
raw = pd.read_csv("data/turingAI_forecasting_challenge_dataset.csv", low_memory=False)
raw["dt"]   = pd.to_datetime(raw["dt"], format="mixed", errors="coerce", utc=True).dt.tz_convert(None)
raw["date"] = raw["dt"].dt.normalize()
sod = raw["dt"].dt.hour * 3600 + raw["dt"].dt.minute * 60 + raw["dt"].dt.second
raw["midday_day"] = pd.to_datetime(
    np.where(sod <= 43200, raw["date"], raw["date"] + pd.Timedelta(days=1))
).normalize()

def daily_series(metric, value_filter=None):
    sub = raw[raw["metric_name"] == metric].copy()
    if value_filter is not None:
        sub = sub[sub["value"] != value_filter]
    return (
        sub.groupby("midday_day", as_index=False)["value"]
        .mean()
        .rename(columns={"midday_day": "date", "value": metric})
        .assign(date=lambda d: pd.to_datetime(d["date"]).dt.normalize())
    )

ead_df   = daily_series("estimated_avoidable_deaths", value_filter=-9999)
opel_df  = daily_series("OPEL")
pct_nctr = daily_series("% of beds occupied by patients with NCtR")
dtas8    = daily_series("No. of DTAs (> 8hrs)")
escal    = daily_series("Escalation beds open")
longstay = daily_series("Beds occupied by long-stay patients (21+ days)")

# Merge everything on date
base = ead_df.rename(columns={"estimated_avoidable_deaths": "ead"})
for df_m, col in [
    (opel_df,  "OPEL"),
    (pct_nctr, "% of beds occupied by patients with NCtR"),
    (dtas8,    "No. of DTAs (> 8hrs)"),
    (escal,    "Escalation beds open"),
    (longstay, "Beds occupied by long-stay patients (21+ days)"),
]:
    base = base.merge(df_m, on="date", how="outer")

base = base.sort_values("date")
base = base[(base["date"] >= WINDOW_START) & (base["date"] <= WINDOW_END)]

# ---------------------------------------------------------------------------
# 2. Add h=1 forecasts and residuals
# ---------------------------------------------------------------------------
pred = pd.read_csv("submission/pred_matrix.csv")
origin_dates = pd.date_range("2024-10-01", periods=len(pred), freq="D")
h1_pred = pd.DataFrame({
    "date":      origin_dates + pd.Timedelta(days=1),
    "predicted": pred["day_1"].values,
})
base = base.merge(h1_pred, on="date", how="left")
base["residual"]    = base["ead"] - base["predicted"]
base["resid_roll7"] = base["residual"].rolling(7, center=True, min_periods=4).mean()

# Normalise each indicator to z-score over the window for an overlay view
def zscore(s):
    return (s - s.mean()) / s.std()

# ---------------------------------------------------------------------------
# 3. Build long-format frames for faceted plot
# ---------------------------------------------------------------------------
crisis_rect = pd.DataFrame({
    "xmin": [CRISIS_START], "xmax": [CRISIS_END],
    "ymin": [-np.inf],      "ymax": [np.inf],
})

panels = []

# Panel 1: EAD actual + forecast
p1 = pd.melt(base[["date", "ead", "predicted"]], id_vars="date",
             value_vars=["ead", "predicted"], var_name="series", value_name="y")
p1["series"] = p1["series"].map({"ead": "Actual EAD", "predicted": "Forecast h=1"})
p1["panel"]  = "1. EAD (actual vs forecast)"
panels.append(p1)

# Panel 2: Residual
p2 = pd.melt(base[["date", "residual", "resid_roll7"]], id_vars="date",
             value_vars=["residual", "resid_roll7"], var_name="series", value_name="y")
p2["series"] = p2["series"].map({"residual": "Daily residual", "resid_roll7": "7-day mean"})
p2["panel"]  = "2. Residual (actual − forecast)"
panels.append(p2)

# Panel 3: OPEL
p3 = base[["date", "OPEL"]].rename(columns={"OPEL": "y"}).copy()
p3["series"] = "OPEL"
p3["panel"]  = "3. OPEL score"
panels.append(p3)

# Panel 4: % beds NCtR + Escalation beds (z-scored for overlay)
nctr_col = "% of beds occupied by patients with NCtR"
escl_col  = "Escalation beds open"
p4a = base[["date", nctr_col]].rename(columns={nctr_col: "y"}).copy()
p4a["series"] = "% beds NCtR"
p4b = base[["date", escl_col]].rename(columns={escl_col: "y"}).copy()
p4b["series"] = "Escalation beds open"
p4 = pd.concat([p4a, p4b], ignore_index=True)
p4["panel"] = "4. Capacity pressure (raw units)"
panels.append(p4)

# Panel 5: DTAs > 8hrs + long-stay patients (z-scored)
dtas_col = "No. of DTAs (> 8hrs)"
ls_col   = "Beds occupied by long-stay patients (21+ days)"
p5a = base[["date", dtas_col]].rename(columns={dtas_col: "y"}).copy()
p5a["series"] = "DTAs > 8hrs"
p5b = base[["date", ls_col]].rename(columns={ls_col: "y"}).copy()
p5b["series"] = "Long-stay patients (21+d)"
p5 = pd.concat([p5a, p5b], ignore_index=True)
p5["panel"] = "5. Boarding / flow blockage"
panels.append(p5)

df_plot = pd.concat(panels, ignore_index=True)

panel_order = [
    "1. EAD (actual vs forecast)",
    "2. Residual (actual − forecast)",
    "3. OPEL score",
    "4. Capacity pressure (raw units)",
    "5. Boarding / flow blockage",
]
df_plot["panel"] = pd.Categorical(df_plot["panel"], categories=panel_order)

color_map = {
    "Actual EAD":                  "#222222",
    "Forecast h=1":                "#e6550d",
    "Daily residual":              "#aaaaaa",
    "7-day mean":                  "#2166ac",
    "OPEL":                        "#d6604d",
    "% beds NCtR":                 "#4393c3",
    "Escalation beds open":        "#d95f02",
    "DTAs > 8hrs":                 "#7b2d8b",
    "Long-stay patients (21+d)":   "#1b7837",
}

# Crisis rectangle data (one rect per panel)
rect_df = pd.DataFrame({
    "panel": panel_order,
    "xmin":  [CRISIS_START] * 5,
    "xmax":  [CRISIS_END]   * 5,
})
rect_df["panel"] = pd.Categorical(rect_df["panel"], categories=panel_order)

p = (
    ggplot(df_plot, aes(x="date", y="y", color="series"))
    + geom_rect(
        data=rect_df,
        mapping=aes(xmin="xmin", xmax="xmax", ymin=-np.inf, ymax=np.inf),
        fill="#fee090", alpha=0.35, inherit_aes=False,
    )
    + geom_hline(yintercept=0, linetype="dashed", color="#888888", size=0.4)
    + geom_line(size=0.55, alpha=0.9, na_rm=True)
    + facet_wrap("~panel", ncol=1, scales="free_y")
    + scale_x_date(date_breaks="1 month", date_labels="%b %Y")
    + scale_color_manual(values=color_map)
    + labs(
        title="Leading indicators around the Feb 15–19 2025 under-prediction episode  (shaded = model misses spike)",
        x=None,
        y=None,
        color=None,
    )
    + theme_bw()
    + theme(
        figure_size=(16, 18),
        strip_text=element_text(size=9, face="bold"),
        axis_text_x=element_text(rotation=30, hjust=1),
        legend_position="bottom",
        legend_box="horizontal",
        subplots_adjust={"hspace": 0.4},
    )
)

p.save("Plots/crisis_indicators.png", dpi=150)
print("Saved Plots/crisis_indicators.png")

# ---------------------------------------------------------------------------
# 4. Print numeric summary for the build-up week (Feb 23 – Mar 1)
# ---------------------------------------------------------------------------
print("\n--- Lead-up week (Feb 8 – Feb 14) vs full-window baseline ---")
buildup = base[(base["date"] >= "2025-02-08") & (base["date"] <= "2025-02-14")]
crisis  = base[(base["date"] >= CRISIS_START)  & (base["date"] <= CRISIS_END)]
baseline = base

cols = {
    "OPEL":    "OPEL",
    "% beds NCtR": "% of beds occupied by patients with NCtR",
    "DTAs>8h": "No. of DTAs (> 8hrs)",
    "Escal beds": "Escalation beds open",
    "Long-stay": "Beds occupied by long-stay patients (21+ days)",
    "EAD":     "ead",
    "Residual": "residual",
}
rows = []
for label, col in cols.items():
    rows.append({
        "metric":   label,
        "window_mean": baseline[col].mean(),
        "buildup_mean": buildup[col].mean(),
        "crisis_mean":  crisis[col].mean(),
    })
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
