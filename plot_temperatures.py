import pandas as pd
from plotnine import (
    ggplot, aes, geom_line, geom_hline, facet_wrap,
    scale_x_date, labs, theme_bw, theme, element_text,
    scale_color_manual
)

wx = pd.read_csv("data/bristol_weather.csv", parse_dates=["date"])

# Reshape to long format with a variable label for each temperature series
mean_df = wx[["date", "temperature_2m_mean"]].copy()
mean_df["variable"] = "Mean temperature"
mean_df = mean_df.rename(columns={"temperature_2m_mean": "temp_c"})

min_df = wx[["date", "temperature_2m_min"]].copy()
min_df["variable"] = "Min temperature"
min_df = min_df.rename(columns={"temperature_2m_min": "temp_c"})

df = pd.concat([mean_df, min_df], ignore_index=True)
df["variable"] = pd.Categorical(df["variable"], categories=["Mean temperature", "Min temperature"])

p = (
    ggplot(df, aes(x="date", y="temp_c", color="variable"))
    + geom_line(size=0.4, alpha=0.8)
    + geom_hline(yintercept=0,  linetype="dashed", color="#2166ac", size=0.6)
    + geom_hline(yintercept=30, linetype="dashed", color="#d6604d", size=0.6)
    + facet_wrap("~variable", ncol=1, scales="free_y")
    + scale_x_date(date_breaks="3 months", date_labels="%b %Y")
    + scale_color_manual(values={"Mean temperature": "#555555", "Min temperature": "#2166ac"})
    + labs(
        title="Bristol daily temperatures (Mar 2023 – Oct 2025)",
        x=None,
        y="Temperature (°C)",
        color=None,
    )
    + theme_bw()
    + theme(
        figure_size=(14, 6),
        strip_text=element_text(size=10, face="bold"),
        axis_text_x=element_text(rotation=30, hjust=1),
        legend_position="none",
        subplots_adjust={"hspace": 0.35},
    )
)

p.save("Plots/bristol_temperatures.png", dpi=150)
print("Saved Plots/bristol_temperatures.png")
