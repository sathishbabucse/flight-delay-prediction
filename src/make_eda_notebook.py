"""
Builds and runs notebooks/01_explore_data.ipynb (Step 3: exploring the data).

Usage:
    python make_eda_notebook.py <flights_full_csv> <notebook_folder> <charts_folder>
"""
import os
import sys

import nbformat as nbf
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor

CSV, NB_DIR, CHART_DIR = [os.path.abspath(a) for a in sys.argv[1:4]]
os.makedirs(NB_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)
HAS_WX = "temp_f" in pd.read_csv(CSV, nrows=5).columns

cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Step 3: Exploring the flight data (January 2024)

**Goal of this notebook:** before we build any model, we look at the data. For each factor we ask one simple question:
*does the share of late flights change when this factor changes?* If it does, the factor is probably useful for the model.

**Data:** 176,142 non-cancelled flights in January 2024 that departed the 10 busiest US airports.
**Target:** `is_late` = 1 if the flight arrived 15 or more minutes late, else 0.

How to read the charts: most charts show **% of flights that were late** for each group. The dashed grey line is the
average for all flights (about 25%). Bars well above the line = riskier groups; bars below = safer groups.

""" + ("*Weather at the departure airport is included (section 12b).*" if HAS_WX else
       "*Weather is not included yet. If you upload the weather file later, we add it and re-run this notebook.*"))

code(f"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CSV = r"{os.path.relpath(CSV, NB_DIR)}"
CHARTS = r"{os.path.relpath(CHART_DIR, NB_DIR)}"   # every chart is also saved here as a PNG for slides

df = pd.read_csv(CSV, parse_dates=["flight_date"])
print(f"{{len(df):,}} flights, {{df.shape[1]}} columns")
df.head()
""")

code("""
# ---- chart style: one consistent look for every chart ----
BLUE, ORANGE, GREY, TEXT, TEXT2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})
OVERALL = df["is_late"].mean()

def save(fig, name):
    fig.savefig(f"{CHARTS}/{name}.png", facecolor="white")
    plt.show()

def late_bar(series_mean, title, subtitle, xlabel, name, horizontal=False, labels=None, highlight=None):
    \"\"\"Bar chart of % late per group, with the overall average as a dashed line.\"\"\"
    vals = series_mean.values * 100
    lab = labels if labels is not None else [str(i) for i in series_mean.index]
    colors = [ORANGE if (highlight is not None and h) else BLUE for h in (highlight if highlight is not None else [False]*len(vals))]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(vals) + 1.6) if horizontal else (10, 4.6))
    if horizontal:
        ax.barh(lab, vals, color=colors, height=0.7)
        ax.axvline(OVERALL * 100, color=GREY, ls="--", lw=1.5)
        ax.invert_yaxis(); ax.set_xlabel("% of flights late (15+ min)"); ax.grid(axis="y", visible=False)
        for y, v in enumerate(vals):
            ax.text(v + 0.4, y, f"{v:.0f}%", va="center", fontsize=9, color=TEXT2)
    else:
        ax.bar(lab, vals, color=colors, width=0.72)
        ax.axhline(OVERALL * 100, color=GREY, ls="--", lw=1.5)
        ax.set_ylabel("% of flights late (15+ min)"); ax.set_xlabel(xlabel); ax.grid(axis="x", visible=False)
    ax.set_title(title + "\\n", loc="left")
    ax.text(0, 1.02, subtitle + f"   (dashed line = all flights, {OVERALL:.0%})", transform=ax.transAxes,
            fontsize=10, color=TEXT2)
    save(fig, name)
""")

# ------------------------------------------------------------------ 1 target
md("""
## 1. How many flights are late? (the target)

First we check the balance of our target. If almost no flights were late, a model could just say "on time" every
time and look accurate. So we need to know this number.
""")
code("""
counts = df["is_late"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(["On time (0)", "Late (1)"], counts.values, color=[BLUE, ORANGE], height=0.6)
for y, v in enumerate(counts.values):
    ax.text(v + 1500, y, f"{v:,}  ({v / len(df):.0%})", va="center", color=TEXT)
ax.set_title("1 in 4 flights arrived late"); ax.set_xlabel("Number of flights"); ax.grid(axis="y", visible=False)
ax.set_xlim(0, counts.max() * 1.3)
save(fig, "01_target_balance")
""")
md("""
**What it shows:** about 75% of flights were on time and 25% were late. This is called an **imbalanced** target
(not 50/50). It is not extreme, but it matters later: a lazy model that always says "on time" would already be 75%
accurate. That is why in Step 6 we will look at more than accuracy (precision, recall, ROC-AUC).
""")

# ------------------------------------------------------------------ 2 delay distribution
md("""
## 2. How late is "late"? (arrival delay in minutes)

`arr_delay_min` is the number behind our target. Negative = arrived early.
""")
code("""
fig, ax = plt.subplots(figsize=(10, 4.4))
clip = df["arr_delay_min"].clip(-60, 180)
ax.hist(clip, bins=np.arange(-60, 182, 3), color=BLUE)
ax.axvline(15, color=ORANGE, lw=2)
ax.text(17, ax.get_ylim()[1] * 0.9, "15 min: late from here on", color=ORANGE, fontsize=10)
ax.set_title("Most flights arrive a little early"); ax.set_xlabel("Arrival delay in minutes (values beyond -60 / 180 grouped at the edges)")
ax.set_ylabel("Number of flights"); ax.grid(axis="x", visible=False)
save(fig, "02_arrival_delay_distribution")
df["arr_delay_min"].describe(percentiles=[.25, .5, .75, .9, .99]).round(1)
""")
md("""
**What it shows:** the typical (median) flight arrived about **4 minutes early**, because airlines pad their schedules.
But the right side has a **long tail**: 10% of flights were 53+ minutes late and 1% were over 3.5 hours late.
This long tail is why we predict *late yes/no* (logistic regression) rather than the exact minutes: the exact
number is very noisy, while the yes/no question is easier and more useful.
""")

# ------------------------------------------------------------------ 3 missing values
md("""
## 3. Missing values

A model can't use blank cells, so we need to know where they are and why.
""")
code("""
miss = df.isna().sum()
miss = miss[miss > 0].to_frame("blank cells")
miss["% of rows"] = (miss["blank cells"] / len(df) * 100).round(1)
miss["why"] = miss.index.map({
    "inbound_sched_turn_min": "No earlier flight by this plane that day (first flight), so no turnaround",
    "origin_late_rate_prev7d": "1 January has no earlier days to look back on",
    "airline_late_rate_prev7d": "1 January has no earlier days to look back on",
    "inbound_arr_delay_min": "Plane's earlier flight was cancelled/diverted, or tail number missing",
})
miss
""")
md("""
**What it shows:** only 4 columns have blanks, and each has a clear reason. None of them is a data error.
In Step 4 we will fill them in a sensible way, for example:
- `inbound_sched_turn_min` blank → the plane had no earlier flight; we already have `has_inbound_flight = 0` to tell the model that, so we can fill the blank with a typical value.
- The 7-day late rates on 1 January → fill with the average late rate.
- `inbound_arr_delay_min` (0.5%) → fill with 0 or drop those rows.
""")

# ------------------------------------------------------------------ 4 airline
md("## 4. Does the airline matter?")
code("""
g = df.groupby("airline_name")["is_late"].agg(["mean", "size"]).sort_values("mean", ascending=False)
late_bar(g["mean"], "Late % varies a lot by airline", "January 2024, flights from the 10 busiest airports",
         "", "04_late_by_airline", horizontal=True, labels=[f"{a}  ({n:,})" for a, n in zip(g.index, g["size"])])
""")
md("""
**What it shows:** the airline makes a real difference: roughly 18% late for the best airlines (Republic,
Allegiant, Delta) versus about 30% for American and 34% for Hawaiian. The number in brackets is how many flights
the airline has; be careful with very small groups like Hawaiian (333 flights), because a few bad days move them a lot.
**For the model:** `airline_code` is a useful feature. It is text, so in Step 4 we turn it into 0/1 columns (one-hot encoding).
""")

# ------------------------------------------------------------------ 5 airport
md("## 5. Does the departure airport matter?")
code("""
g = df.groupby("origin")["is_late"].mean().sort_values(ascending=False)
late_bar(g, "Chicago and Dallas had the most late flights", "% of departures that arrived 15+ min late, by departure airport",
         "", "05_late_by_origin", horizontal=True)
""")
md("""
**What it shows:** Chicago O'Hare (ORD, 32%) and Dallas (DFW, 30%) were the worst in January, and Los Angeles
(LAX, 19%) the best. That fits the season: January brings snow and ice to Chicago, Denver and Dallas, while
LA and Phoenix are mild. **For the model:** `origin` is useful (one-hot encoded). Weather data would help explain *why*.
""")

# ------------------------------------------------------------------ 6 day of month
md("## 6. Day by day through January")
code("""
g = df.groupby("day_of_month")["is_late"].mean() * 100
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(g.index, g.values, color=BLUE, lw=2, marker="o", ms=5)
ax.axhline(OVERALL * 100, color=GREY, ls="--", lw=1.5)
for d in [9, 15]:
    ax.annotate(f"{g[d]:.0f}% on {d} Jan", (d, g[d]), xytext=(8, 4), textcoords="offset points", fontsize=9, color=TEXT2)
ax.set_title("Some days were far worse than others"); ax.set_xlabel("Day of January 2024")
ax.set_ylabel("% of flights late"); ax.set_xticks(range(1, 32, 2)); ax.set_ylim(0, 60)
save(fig, "06_late_by_day")
""")
md("""
**What it shows:** most days sit between 10% and 30%, but a few days spike to **around 50%**: 9 January and
12 to 16 January. Those dates line up with the winter storms and the extreme cold snap that hit much of the US that week.
This is the clearest sign that **weather** matters a lot; section 12b looks at it directly.
It also shows why the "previous 7 days late rate" columns help: bad spells last for several days.
""")

# ------------------------------------------------------------------ 7 hour
md("## 7. Does the time of departure matter?")
code("""
g = df.groupby("sched_dep_hour")["is_late"].mean()
late_bar(g, "Delays build up through the day", "% late by scheduled departure hour (local time)",
         "Scheduled departure hour (0 = midnight, 18 = 6 pm)", "07_late_by_hour")
""")
md("""
**What it shows:** this is one of the clearest patterns. Early-morning flights (5 to 7 am) are late only 12 to 17%
of the time, rising steadily to about **30% by 6 pm**, then falling again late at night. The reason is the
*knock-on effect*: planes fly several trips a day, and every small delay passes on to the next trip.
**For the model:** `sched_dep_hour` (or the simpler `time_of_day`) is a strong feature. Notice it is **not a straight
line** (up, then down). Logistic regression only draws straight-line effects for a number, so using `time_of_day`
as a category, or one-hot encoding the hour, will work better than the raw hour number.
""")

# ------------------------------------------------------------------ 8 weekday
md("## 8. Does the day of the week matter?")
code("""
order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
g = df.groupby("day_name")["is_late"].mean().reindex(order)
late_bar(g, "Wednesday and Thursday were the calmest days", "% late by day of week, January 2024", "", "08_late_by_weekday")
""")
md("""
**What it shows:** Wednesday and Thursday were around 19% late, the other days 26 to 30%. Careful though: January has
only 4 or 5 of each weekday, so one stormy Tuesday can change that day's bar a lot. With the full year this pattern
will be more reliable. Weekend vs weekday on its own (`is_weekend`) shows little difference.
""")

# ------------------------------------------------------------------ 9 inbound
md("## 9. The incoming plane (our strongest feature)")
code("""
bins = [-10000, 0, 15, 30, 60, 120, 100000]
labels = ["On time / early\\nor first flight", "1-15 min", "16-30 min", "31-60 min", "61-120 min", "Over 2 hours"]
g = df.groupby(pd.cut(df["inbound_arr_delay_min"], bins, labels=labels), observed=True)["is_late"].mean()
late_bar(g, "A late incoming plane means a late flight", "% late by how late the same plane arrived on its previous flight that day",
         "How late the incoming plane was", "09_late_by_inbound_delay")
""")
md("""
**What it shows:** when the incoming plane was on time, only 17% of flights ended up late. When it was more than an
hour late, about **80%** were late. This is by far the strongest pattern in the data.

**Important caution (a classic exam question!):** this value is only known *after the incoming plane lands*, which
is shortly before our flight leaves. That's fine if our model is used at the airport an hour before departure, but
not if it is used when booking a ticket weeks earlier. In the report we should say which situation we are modelling.
""")

# ------------------------------------------------------------------ 10 turnaround
md("## 10. Turnaround time: how much buffer does the plane have?")
code("""
bins = [0, 45, 60, 90, 180, 2000]
labels = ["Up to 45 min", "46-60 min", "61-90 min", "91-180 min", "Over 3 hours"]
g = df.groupby(pd.cut(df["inbound_sched_turn_min"], bins, labels=labels), observed=True)["is_late"].mean()
late_bar(g, "Tight turnarounds are riskier", "% late by planned time between the plane's previous arrival and this departure",
         "Planned turnaround time", "10_late_by_turnaround")
""")
md("""
**What it shows:** with 45 minutes or less to turn the plane around, 32% of flights were late; with 1 to 3 hours,
only about 20%. Very long gaps (3+ hours) are late more often again, probably because those planes sat out a
disruption or were swapped. Again **not a straight line**, so grouping this into bands may work better than the raw number.
""")

# ------------------------------------------------------------------ 11 busyness + past rate
md("## 11. Airport busyness and recent airport performance")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
b = pd.cut(df["origin_deps_same_hour"], [0, 20, 30, 40, 50, 60, 100], labels=["≤20", "21-30", "31-40", "41-50", "51-60", "60+"])
g1 = df.groupby(b, observed=True)["is_late"].mean() * 100
q = pd.qcut(df["origin_late_rate_prev7d"], 5, labels=["Best 20%", "2nd", "3rd", "4th", "Worst 20%"])
g2 = df.groupby(q, observed=True)["is_late"].mean() * 100
for ax, g, t, xl in [(axes[0], g1, "Busier hours: slightly more late", "Departures scheduled at the airport in that hour"),
                     (axes[1], g2, "A bad recent week predicts more delays", "Airport's late rate over the previous 7 days (5 groups)")]:
    ax.bar(g.index.astype(str), g.values, color=BLUE, width=0.72)
    ax.axhline(OVERALL * 100, color=GREY, ls="--", lw=1.5)
    ax.set_title(t, fontsize=12); ax.set_xlabel(xl); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("% of flights late")
save(fig, "11_busyness_and_recent_rate")
""")
md("""
**What it shows:**
- **Left:** quiet hours (20 or fewer departures) were 20% late, busy hours about 26%. A real but **small** effect.
- **Right:** when the airport had a bad previous week, flights were late 37% of the time, versus 19% after a good week.
  Recent performance carries useful information (weather spells, staff shortages, and so on).
""")

# ------------------------------------------------------------------ 12 distance
md("## 12. Does flight distance matter?")
code("""
b = pd.cut(df["distance_miles"], [0, 500, 1000, 1500, 2000, 5000], labels=["Under 500", "500-1000", "1000-1500", "1500-2000", "Over 2000"])
g = df.groupby(b, observed=True)["is_late"].mean()
late_bar(g, "Distance barely matters", "% late by flight distance in miles", "Distance (miles)", "12_late_by_distance")
""")
md("""
**What it shows:** all distance groups are between 22% and 27%. Distance has **very little** effect on its own.
That is a useful finding too: not every column we have is helpful. We can keep it in the model and let the
model tell us it is weak, or leave it out to keep things simple.
""")

# ------------------------------------------------------------------ 12b weather
if HAS_WX:
    md("""
## 12b. Weather at the departure airport

For each flight we took the last hourly weather report from the airport's official weather station at or before the
scheduled departure time. Four measurements: temperature, wind speed, visibility and rain/snow in the past hour.
""")
    code("""
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
specs = [
    ("temp_f", [-30, 20, 32, 45, 60, 100], ["Below 20°F", "20-32°F", "33-45°F", "46-60°F", "Above 60°F"], "Temperature", "Freezing weather means more delays"),
    ("wind_knots", [-1, 5, 10, 15, 20, 60], ["0-5", "6-10", "11-15", "16-20", "Over 20"], "Wind speed (knots)", "Strong wind doubles the late share"),
    ("visibility_miles", [-1, 1, 3, 6, 11], ["Under 1", "1-3", "3-6", "Clear (6+)"], "Visibility (miles)", "Poor visibility: over 40% late"),
    ("precip_inches", [-1, 0, 0.01, 0.05, 9], ["None", "Trace to 0.01", "0.01-0.05", "Over 0.05"], "Rain or snow in past hour (inches)", "Any rain or snow raises the late share"),
]
for ax, (c, bins, labels, xl, t) in zip(axes.flat, specs):
    g = df.groupby(pd.cut(df[c], bins, labels=labels), observed=True)["is_late"].mean() * 100
    ax.bar(g.index.astype(str), g.values, color=BLUE, width=0.72)
    ax.axhline(OVERALL * 100, color=GREY, ls="--", lw=1.5)
    ax.set_title(t, fontsize=12); ax.set_xlabel(xl); ax.grid(axis="x", visible=False)
for ax in axes[:, 0]:
    ax.set_ylabel("% of flights late")
fig.tight_layout()
save(fig, "12b_weather")
print("Blank weather cells:", df[["temp_f", "wind_knots", "visibility_miles", "precip_inches"]].isna().mean().round(4).to_dict())
""")
    md("""
**What it shows:** all four weather measures matter, and clearly more than distance or busyness do:
- **Wind**: 22% late in calm air vs about **49%** when the wind is over 20 knots.
- **Visibility**: in fog, snow or heavy rain (under 3 miles) over **40%** of flights were late, against 23% in clear air.
- **Rain/snow**: any precipitation in the past hour roughly doubles the late share (22% → 39% to 49%).
- **Temperature**: freezing weather (32°F or below) means 34% late vs 23% otherwise (de-icing, snow clearing).

About 0.6% of flights have no weather report within 90 minutes; we fill those in Step 4.
Remember these are **departure-airport** conditions only. Weather at the destination matters too, but we don't have it.
""")

# ------------------------------------------------------------------ 13 outliers
md("""
## 13. Outliers (extreme values)

An outlier is a value far away from the rest. We check the main number columns for extremes.
""")
code("""
cols = ["arr_delay_min", "inbound_arr_delay_min", "inbound_sched_turn_min", "sched_duration_min", "distance_miles",
        "origin_deps_same_hour"]
summary = df[cols].describe(percentiles=[.01, .5, .99]).T[["min", "1%", "50%", "99%", "max"]].round(0)
summary["rows above 99%"] = [(df[c] > df[c].quantile(.99)).sum() for c in cols]
summary
""")
code("""
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.boxplot([df["inbound_arr_delay_min"].dropna().clip(upper=600)], vert=False, widths=0.5, patch_artist=True,
           boxprops=dict(facecolor=BLUE, color=BLUE), medianprops=dict(color="white", lw=2),
           flierprops=dict(marker="o", ms=3, mfc=ORANGE, mec=ORANGE, alpha=0.3), whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
ax.set_yticks([]); ax.set_xlabel("Incoming plane's arrival delay in minutes (capped at 600 for display)")
ax.set_title("Most incoming planes are on time; a few are hours late"); ax.grid(axis="y", visible=False)
save(fig, "13_outliers_inbound_delay")
""")
md("""
**What it shows:** the box (the middle half of flights) sits close to 0, but there is a long trail of dots
(outliers) out to many hours. Some arrival delays reach 30 hours.

**Are they errors?** No. They are real, rare events (a plane stuck overnight by a storm or a mechanical issue), so we
keep them. But very large numbers can pull a logistic regression around, so in Step 4 we will **cap** them, for example
at 300 minutes, so that "5 hours late" and "30 hours late" are treated the same: "very late".
""")

# ------------------------------------------------------------------ 14 correlations
md("""
## 14. Which number columns move together with `is_late`? (correlation)

Correlation is a number from -1 to +1. Positive = when this column goes up, late flights become more common.
Near 0 = no straight-line link. It only measures **straight-line** links, so a factor with an up-then-down pattern
(like the hour of day) can show a small correlation and still be useful.
""")
code("""
num = df.select_dtypes("number").drop(columns=["flight_id", "flight_number", "sched_dep_time", "arr_delay_min", "month"])
corr = num.corr()["is_late"].drop("is_late").sort_values()
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(corr.index, corr.values, color=[ORANGE if v > 0 else BLUE for v in corr.values], height=0.7)
ax.axvline(0, color=TEXT2, lw=1)
for y, v in enumerate(corr.values):
    ax.text(v + (0.005 if v >= 0 else -0.005), y, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9, color=TEXT2)
ax.set_title("Correlation of each column with is_late"); ax.set_xlabel("Correlation (orange = more late, blue = less late)")
ax.grid(axis="y", visible=False); ax.set_xlim(-0.2, 0.42)
save(fig, "14_correlation_with_target")
""")
md("""
**What it shows:** `inbound_arr_delay_min` (+0.33) stands far ahead. The recent 7-day late rates (+0.14 and +0.13)
and the departure hour (+0.09) come next. `is_morning_rush` is negative: morning flights are late less often.
Distance, flight duration and weekend are close to zero.

`days_to_holiday` shows -0.12, but be careful: in January the closest holidays are 1 January and 15 January, and
the worst storm days happened right around 15 January. So this is probably the **storm**, not the holiday.
Correlation is not causation, a good point to make in your presentation.
""")
code("""
# Pairs of feature columns that are strongly correlated with EACH OTHER (|r| > 0.7)
c = num.drop(columns="is_late").corr().abs()
pairs = [(a, b, round(c.loc[a, b], 2)) for i, a in enumerate(c.columns) for b in c.columns[i + 1:] if c.loc[a, b] > 0.7]
pd.DataFrame(pairs, columns=["column A", "column B", "correlation"])
""")
md("""
**What it shows:** some columns carry almost the same information (for example `distance_miles` and
`sched_duration_min` at 0.97: longer flights take longer, of course). This is called **multicollinearity**. It
doesn't hurt predictions much, but it makes logistic regression coefficients unstable and hard to read. In Step 4
we will keep only one from each pair (for example keep distance, drop scheduled duration).

## Summary: what we learned

| Factor | Effect on late % | Use in the model? |
|---|---|---|
| Incoming plane's delay | Very strong (17% → 80%+) | Yes, cap extreme values |
| Time of day | Strong (12% early morning → 30% evening) | Yes, as categories |
| Airline | Clear (18% → 30%) | Yes, one-hot |
| Departure airport | Clear (19% → 32%) | Yes, one-hot |
| Previous 7-day late rate | Clear (19% → 37%) | Yes |
| Turnaround time | Moderate, up-then-down | Yes, in bands |
| Specific bad days (storms) | Very strong | Weather captures much of it |
| Weather: wind, visibility, rain, freezing | Strong (22% → 40-49%) | Yes |
| Busyness | Small | Optional |
| Distance, weekend | Almost none | Optional |

**Next (Step 4):** fill the blanks, cap the outliers, drop duplicate-information columns, turn text into numbers,
and split the data into 80% training and 20% testing.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = os.path.join(NB_DIR, "01_explore_data.ipynb")
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": NB_DIR}})
nbf.write(nb, path)
print("saved", path)
