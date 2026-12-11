"""
Builds and runs notebooks/02_model.ipynb (Steps 4-7: prepare, train logistic regression, evaluate, compare).
Also writes model/model_for_app.json (everything the web app needs) and model/results.json (numbers for the report).

Usage:
    python make_model_notebook.py <flights_full_csv> <notebook_folder> <charts_folder> <model_folder>
"""
import os
import sys

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

CSV, NB_DIR, CHART_DIR, MODEL_DIR = [os.path.abspath(a) for a in sys.argv[1:5]]
for d in (NB_DIR, CHART_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)
rel = lambda p: os.path.relpath(p, NB_DIR)

cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Steps 4 to 7: Predicting late flights with logistic regression

* **Step 4: Prepare** the data: fill blanks, cap extreme values, turn text into numbers, split into training and test sets.
* **Step 5: Train** a logistic regression and read its coefficients as **odds ratios**.
* **Step 6: Evaluate** it on flights it has never seen.
* **Step 7: Compare** it with two other models.

Each code cell prints a plain-English line saying what the result means.
""")

code(f"""
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
warnings.filterwarnings("ignore")

CSV = r"{rel(CSV)}"
CHARTS = r"{rel(CHART_DIR)}"
MODEL = r"{rel(MODEL_DIR)}"
SEED = 42

BLUE, ORANGE, AQUA, GREY, TEXT, TEXT2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({{
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "figure.dpi": 110,
    "savefig.dpi": 200, "savefig.bbox": "tight"}})
def save(fig, name):
    fig.savefig(f"{{CHARTS}}/{{name}}.png", facecolor="white"); plt.show()

df = pd.read_csv(CSV, parse_dates=["flight_date"])
HAS_WEATHER = "temp_f" in df.columns and df["temp_f"].notna().mean() > 0.5
print(f"{{len(df):,}} flights loaded. Weather columns: {{'yes' if HAS_WEATHER else 'no'}}.")
""")

# ------------------------------------------------------------------ STEP 4
md("""
## Step 4: Prepare the data

### 4a. Choose the columns (features)
We keep only columns that are **known before departure** and that the exploration (Step 3) showed are useful.
We leave out:
* `arr_delay_min`: it *is* the answer (is_late is made from it).
* IDs such as `flight_id` and `flight_number`: they are labels, not information.
* Duplicates: `sched_duration_min` (same information as distance), `day_of_week` (we use `day_name`),
  `sched_dep_hour` (we use `time_of_day`, since the hour effect goes up and then down).
* `has_inbound_flight` and `is_weekend`: they repeat information already in `turnaround_band` ("first flight")
  and `day_name` (Sat/Sun). Keeping both copies confuses the coefficients (perfect multicollinearity).
* `day_of_month` and `days_to_holiday`: in a single month these mostly pick up *which storm week it was*, which
  won't repeat next year. Weather columns are the honest way to capture storms.
""")
code("""
NUMERIC = ["inbound_arr_delay_min", "origin_late_rate_prev7d", "airline_late_rate_prev7d",
           "origin_deps_same_hour", "dest_arrs_same_hour", "distance_miles"]
BINARY = ["is_holiday"]
CATEGORY = ["airline_code", "origin", "dest_group", "time_of_day", "day_name", "turnaround_band"]
WEATHER = ["temp_f", "wind_knots", "visibility_miles", "precip_inches"] if HAS_WEATHER else []
NUMERIC += WEATHER
""")

md("""
### 4b. New helper columns
* **dest_group**: the destination airport. There are 272 of them, many with only a few flights, so we keep the
  10 busiest destinations and group the rest as "Other". Fewer, better-filled
  categories give steadier odds ratios.
* **turnaround_band**: Step 3 showed turnaround time has an up-then-down effect, so we turn it into bands (categories)
  instead of using the raw number. Flights with no earlier flight that day get their own band, "first flight".
  A small group (about 3,000 flights) is odd: the plane's previous flight was *scheduled* to land after this flight
  was *scheduled* to leave. That usually means the airline swapped planes because of a disruption, and 92% of these
  flights were late. They get their own band, "plane due after departure". Note this is only known on the day.
* **is_freezing** (only with weather): 1 if it is at or below 32°F, when de-icing and snow slow everything down.
""")
code("""
TOP_DEST = df["dest"].value_counts().head(10).index.tolist()  # by flight count only (no target information)

def add_helpers(d):
    d = d.copy()
    d["dest_group"] = d["dest"].where(d["dest"].isin(TOP_DEST), "Other")
    t = d["inbound_sched_turn_min"]
    d["turnaround_band"] = np.select(
        [d["has_inbound_flight"] == 0, t.isna(), t <= 45, t <= 60, t <= 90, t <= 180],
        ["first flight", "plane due after departure", "up to 45 min", "46-60 min", "61-90 min", "91-180 min"],
        "over 3 hours")
    if HAS_WEATHER:
        d["is_freezing"] = (d["temp_f"] <= 32).astype(float).where(d["temp_f"].notna())
    return d

df = add_helpers(df)
if HAS_WEATHER:
    BINARY.append("is_freezing")
print("Top 10 destinations:", ", ".join(TOP_DEST))
df["turnaround_band"].value_counts()
""")

md("""
### 4c. Split into training (80%) and test (20%) sets
The model learns from the **training set**. We then check it on the **test set**: flights it has never seen,
just like real future flights. If we tested on the training flights, we would be marking our own homework.
`stratify` keeps the same 25% late share in both sets.
""")
code("""
X = df[NUMERIC + BINARY + CATEGORY]
y = df["is_late"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
print(f"Training: {len(X_train):,} flights ({y_train.mean():.1%} late).  Test: {len(X_test):,} flights ({y_test.mean():.1%} late).")
""")

md("""
### 4d. Fill blanks and cap extremes, using the TRAINING set only
* Blank 7-day late rates (1 January) → the training average.
* Blank inbound delay (earlier flight cancelled) → 0.
* Weather blanks (no report) → training median; rain blanks → 0.
* Cap inbound delay at -60 and +300 minutes, so a 30-hour delay counts the same as a 5-hour delay ("very late").

We work out the fill values from the training set **only**, then apply them to both sets. Using the test set to
work them out would leak a little information from the "future" flights. This is a common exam point.
""")
code("""
FILL = {"origin_late_rate_prev7d": X_train["origin_late_rate_prev7d"].mean(),
        "airline_late_rate_prev7d": X_train["airline_late_rate_prev7d"].mean(),
        "inbound_arr_delay_min": 0.0}
if HAS_WEATHER:
    FILL.update({"temp_f": X_train["temp_f"].median(), "wind_knots": X_train["wind_knots"].median(),
                 "visibility_miles": X_train["visibility_miles"].median(), "precip_inches": 0.0,
                 "is_freezing": 0.0})
CAP = {"inbound_arr_delay_min": (-60, 300)}
if HAS_WEATHER:
    CAP.update({"precip_inches": (0, 0.5), "wind_knots": (0, 40)})

def clean(d):
    d = d.fillna(FILL)
    for c, (lo, hi) in CAP.items():
        d[c] = d[c].clip(lo, hi)
    return d

X_train, X_test = clean(X_train), clean(X_test)
print("Blank cells left in training set:", int(X_train.isna().sum().sum()), "| in test set:", int(X_test.isna().sum().sum()))
""")

md("""
### 4e. Turn text into numbers and put numbers on the same scale
* **One-hot encoding**: a model needs numbers, so `airline_code = DL` becomes a 0/1 column "airline_code_DL".
  One category per group is left out as the **reference**: we use the most common one (for example the most common airline). Every other category is compared with it.
* **Scaling** (StandardScaler): numbers like distance (hundreds of miles) and late rate (0 to 1) are put on the same
  scale (mean 0, standard deviation 1), so the model treats them fairly and trains reliably.
""")
code("""
# reference category = the most common one in each group (easier to read than an alphabetical first)
REF_LEVELS = [X_train[c].mode()[0] for c in CATEGORY]
prep = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("bin", "passthrough", BINARY),
    ("cat", OneHotEncoder(drop=REF_LEVELS, handle_unknown="ignore", sparse_output=False), CATEGORY),
])
prep.fit(X_train)
names = list(prep.get_feature_names_out())
print(f"{len(X_train.columns)} columns became {len(names)} model inputs after one-hot encoding.")
ref = dict(zip(CATEGORY, REF_LEVELS))
print("Reference (left-out) category for each group:", ref)
""")

# ------------------------------------------------------------------ STEP 5
md("""
## Step 5: Train the logistic regression

Logistic regression adds up the inputs, each multiplied by a weight (coefficient), and squeezes the total into a
probability between 0 and 1 with the S-shaped **sigmoid** curve:

  probability of late = 1 / (1 + e^-(b0 + b1·x1 + b2·x2 + ...))

`class_weight="balanced"` tells the model that late flights (only 25%) matter as much as on-time ones.
Without it, the model leans towards always saying "on time".

We train **two versions**:
* **Gate model** (main): uses everything, including how late the incoming plane is. For predicting about an hour before departure.
* **Booking model**: the same without the incoming-plane columns. For predicting at the time of booking.
""")
code("""
logreg = Pipeline([("prep", prep), ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
logreg.fit(X_train, y_train)

BOOK_DROP = ["inbound_arr_delay_min"]
prep_b = ColumnTransformer([
    ("num", StandardScaler(), [c for c in NUMERIC if c not in BOOK_DROP]),
    ("bin", "passthrough", [c for c in BINARY if c not in BOOK_DROP]),
    ("cat", OneHotEncoder(drop=REF_LEVELS, handle_unknown="ignore", sparse_output=False), CATEGORY)])
logreg_book = Pipeline([("prep", prep_b), ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
logreg_book.fit(X_train.drop(columns=BOOK_DROP), y_train)
print("Both models trained.")
""")

md("""
### Reading the coefficients as odds ratios
**Odds** = chance of late ÷ chance of on time. For example, 25% late means odds of 25:75 = 0.33.
An **odds ratio** (OR) = e^coefficient says how the odds change:
* OR = 1.0 → no effect. OR = 1.5 → odds of being late are 50% higher. OR = 0.7 → 30% lower.
* For a **category** (e.g. airline = AA), it compares with the reference category.
* For a **number**, we turn the scaled coefficient back into a sensible real-world step (e.g. "per 10 minutes").
""")
code("""
coef = pd.Series(logreg.named_steps["model"].coef_[0], index=names)
sd = dict(zip(NUMERIC, prep.named_transformers_["num"].scale_))
STEP = {"inbound_arr_delay_min": (10, "per 10 min the incoming plane is late"),
        "origin_late_rate_prev7d": (0.10, "per +10 points in airport's 7-day late %"),
        "airline_late_rate_prev7d": (0.10, "per +10 points in airline's 7-day late %"),
        "origin_deps_same_hour": (10, "per 10 more departures in that hour"),
        "dest_arrs_same_hour": (10, "per 10 more arrivals at destination in that hour"),
        "distance_miles": (500, "per 500 miles"),
        "temp_f": (10, "per 10°F warmer"), "wind_knots": (10, "per 10 knots more wind"),
        "visibility_miles": (1, "per 1 mile more visibility"), "precip_inches": (0.1, "per 0.1 inch rain/snow in the hour")}
rows = []
for n, b in coef.items():
    kind, col = n.split("__", 1)
    if kind == "num":
        step, label = STEP[col]
        rows.append((label, np.exp(b / sd[col] * step), "number"))
    elif kind == "bin":
        rows.append((f"{col} = 1 (vs 0)", np.exp(b), "yes/no"))
    else:
        grp = next(c for c in CATEGORY if col.startswith(c + "_"))
        rows.append((f"{grp}: {col[len(grp)+1:]} (vs {ref[grp]})", np.exp(b), "category"))
odds = pd.DataFrame(rows, columns=["feature", "odds_ratio", "type"]).sort_values("odds_ratio")
odds["meaning"] = odds["odds_ratio"].map(lambda r: f"{(r-1)*100:+.0f}% odds of late")
odds.round(3)
""")
code("""
show = pd.concat([odds[odds["type"] != "category"],
                  odds[odds["feature"].str.startswith(("time_of_day", "turnaround_band"))]]).sort_values("odds_ratio")
show = show[~show["feature"].str.contains("plane due after departure")]  # OR ~80, shown in the table instead
fig, ax = plt.subplots(figsize=(10, 0.36 * len(show) + 1.4))
ax.barh(show["feature"], show["odds_ratio"] - 1, left=1, color=[ORANGE if v > 1 else BLUE for v in show["odds_ratio"]], height=0.7)
ax.axvline(1, color=TEXT2, lw=1.2)
ax.set_xscale("log"); ax.set_xlim(0.4, 3.5); ax.set_xticks([0.5, 1, 2, 3]); ax.set_xticklabels(["0.5", "1 (no effect)", "2", "3"]); ax.minorticks_off()
for yv, v in enumerate(show["odds_ratio"]):
    ax.text(v * (1.03 if v >= 1 else 0.97), yv, f"{v:.2f}", va="center", ha="left" if v >= 1 else "right", fontsize=8.5, color=TEXT2)
ax.set_title("What raises or lowers the odds of a late arrival")
ax.set_xlabel("Odds ratio (log scale). Orange = more likely late, blue = less likely.")
ax.grid(axis="y", visible=False)
save(fig, "21_odds_ratios")
""")
code("""
def orv(start): return float(odds.loc[odds["feature"].str.startswith(start), "odds_ratio"].iloc[0])
print(f"- Each extra 10 minutes the incoming plane is late multiplies the odds of a late arrival by {orv('per 10 min the incoming'):.2f}.")
print(f"- A +10 point worse airport week multiplies the odds by {orv('per +10 points in airport'):.2f}.")
ev = odds[odds["feature"].str.startswith("time_of_day")].set_index("feature")["odds_ratio"]
print(f"- Time of day vs afternoon: " + ", ".join(f"{k.split(': ')[1].split(' (vs')[0]} {v:.2f}" for k, v in ev.items()))
air = odds[odds["feature"].str.startswith("airline_code")].sort_values("odds_ratio")
print(f"- Best airline vs reference ({ref['airline_code']}): {air.iloc[0]['feature']} OR {air.iloc[0]['odds_ratio']:.2f}; worst: {air.iloc[-1]['feature']} OR {air.iloc[-1]['odds_ratio']:.2f}")
""")

# ------------------------------------------------------------------ STEP 6
md("""
## Step 6: Evaluate on the test set (flights the model never saw)

* **Accuracy**: share of all predictions that were right.
* **Precision**: of the flights we *called* late, how many really were late? (Are our alarms trustworthy?)
* **Recall**: of the flights that really were late, how many did we catch? (Do we miss many?)
* **F1**: one number balancing precision and recall.
* **ROC-AUC**: how well the model *ranks* flights from risky to safe, ignoring any cut-off. 0.5 = coin flip, 1.0 = perfect.

**Baseline:** a "model" that always says *on time* already gets about 75% accuracy but catches 0 late flights.
That's why accuracy alone is misleading here.
""")
code("""
def scores(name, y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    return {"model": name, "threshold": round(thr, 2), "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, prob) if len(set(prob)) > 1 else 0.5}

p_test = logreg.predict_proba(X_test)[:, 1]
p_book = logreg_book.predict_proba(X_test.drop(columns=BOOK_DROP))[:, 1]
res = [scores("Always 'on time' (baseline)", y_test, np.zeros(len(y_test)), 0.5),
       scores("Logistic regression, gate model", y_test, p_test, 0.5),
       scores("Logistic regression, booking model", y_test, p_book, 0.5)]
pd.DataFrame(res).round(3)
""")

md("""
### Choosing the cut-off (threshold)
The model gives a probability; we call a flight "late" when it is above a **threshold** (default 0.5).
A lower threshold catches more late flights (higher recall) but raises more false alarms (lower precision).
We pick the threshold with the best F1 **using part of the training set** (a validation split), never the test set.
""")
code("""
Xa, Xv, ya, yv = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)
tmp = Pipeline([("prep", prep), ("model", LogisticRegression(class_weight="balanced", max_iter=2000))]).fit(Xa, ya)
pv = tmp.predict_proba(Xv)[:, 1]
grid = np.arange(0.2, 0.86, 0.01)
f1s = [f1_score(yv, (pv >= t).astype(int)) for t in grid]
BEST_T = float(grid[int(np.argmax(f1s))])
res.append(scores("Logistic regression, gate model (tuned threshold)", y_test, p_test, BEST_T))
table = pd.DataFrame(res).round(3)
print(f"Best threshold on validation data: {BEST_T:.2f}")
table
""")
code("""
pred = (p_test >= BEST_T).astype(int)
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.imshow([[1, 0], [0, 1]], cmap=plt.matplotlib.colors.ListedColormap(["#f3f6fb", "#d6e6fa"]))
lab = [["Correct: on time", "False alarm"], ["Missed late flight", "Correct: late"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}\\n{lab[i][j]}", ha="center", va="center", fontsize=12, color=TEXT)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted on time", "Predicted late"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actually on time", "Actually late"])
ax.grid(False); ax.set_title(f"Confusion matrix (test set, threshold {BEST_T:.2f})")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "22_confusion_matrix")
tn, fp, fn, tp = cm.ravel()
print(f"Of {tp+fn:,} late flights, the model caught {tp:,} ({tp/(tp+fn):.0%}). "
      f"Of {tp+fp:,} flights it flagged as late, {tp:,} really were ({tp/(tp+fp):.0%}).")
""")
code("""
fig, ax = plt.subplots(figsize=(6.6, 6))
for p, nm, col in [(p_test, "Gate model", BLUE), (p_book, "Booking model", ORANGE)]:
    fpr, tpr, _ = roc_curve(y_test, p)
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{nm} (AUC {roc_auc_score(y_test, p):.2f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1.2, label="Coin flip (AUC 0.50)")
ax.set_xlabel("False alarm rate (on-time flights flagged late)"); ax.set_ylabel("Catch rate (late flights caught)")
ax.set_title("ROC curve: higher and further left is better"); ax.legend(loc="lower right", frameon=False)
save(fig, "23_roc_curve")
""")
code("""
# Does a predicted 60% really mean about 60% late? (calibration)
bins = pd.cut(p_test, np.linspace(0, 1, 11))
cal = pd.DataFrame({"bin": bins, "y": y_test.values}).groupby("bin", observed=True)["y"].agg(["mean", "size"])
cal.index = [f"{int(b.left*100)}-{int(b.right*100)}%" for b in cal.index]
cal.columns = ["actual late share", "flights"]
print("Note: class_weight='balanced' makes the probabilities run high (it pretends late flights are as common as on-time ones).")
print("So read them as a RISK SCORE for ranking, not as an exact chance. The app shows both a risk level and the score.")
cal.round(3)
""")

# ------------------------------------------------------------------ STEP 7
md("""
## Step 7: Compare with two other models

* **Decision tree**: a flowchart of yes/no questions. Easy to draw, but it can overfit.
* **Gradient boosting** (HistGradientBoosting): hundreds of small trees, each fixing the previous ones' mistakes.
  Usually the most accurate on tables like ours, but much harder to explain.

The trees can handle the raw columns, so they get the same prepared inputs for a fair comparison.
""")
code("""
models = {
    "Decision tree (depth 8)": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=SEED),
    "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=SEED),
}
comp = [scores("Logistic regression (gate)", y_test, p_test, 0.5)]
for nm, m in models.items():
    pipe = Pipeline([("prep", prep), ("model", m)]).fit(X_train, y_train)
    comp.append(scores(nm, y_test, pipe.predict_proba(X_test)[:, 1], 0.5))
comp = pd.DataFrame(comp).round(3)
comp
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(comp["model"], comp["roc_auc"], color=[BLUE, GREY, GREY], height=0.6)
for yv, v in enumerate(comp["roc_auc"]):
    ax.text(v + 0.005, yv, f"{v:.3f}", va="center", color=TEXT2)
ax.set_xlim(0.5, 1); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("ROC-AUC on test set (0.5 = coin flip, 1 = perfect)")
ax.set_title("Logistic regression vs other models")
save(fig, "24_model_comparison")
gap = comp.loc[comp["model"] == "Gradient boosting", "roc_auc"].iloc[0] - comp.loc[0, "roc_auc"]
print(f"Gradient boosting is {gap:+.3f} AUC vs logistic regression. "
      + ("A small gap: logistic regression gives up little accuracy and is far easier to explain." if gap < 0.04 else
         "A noticeable gap: the trees find patterns (interactions) a straight-line model can't. Worth mentioning as a limitation."))
""")

# ------------------------------------------------------------------ export
md("""
## Save the model for the app
The app does the same maths in the browser: scale the inputs, multiply by the coefficients, add up, apply the sigmoid.
""")
code("""
num_t = prep.named_transformers_["num"]
cat_t = prep.named_transformers_["cat"]
export = {
    "intercept": float(logreg.named_steps["model"].intercept_[0]),
    "threshold": BEST_T,
    "numeric": [{"name": c, "mean": float(m), "sd": float(s), "coef": float(coef[f"num__{c}"]),
                 "fill": float(FILL.get(c, m)), "cap": CAP.get(c)} for c, m, s in zip(NUMERIC, num_t.mean_, num_t.scale_)],
    "binary": [{"name": c, "coef": float(coef[f"bin__{c}"])} for c in BINARY],
    "categorical": [{"name": c, "reference": str(ref[c]),
                     "levels": {str(l): float(coef.get(f"cat__{c}_{l}", 0.0)) for l in cats}}
                    for c, cats in zip(CATEGORY, cat_t.categories_)],
    "base_late_rate": float(y.mean()),
    "calibration": [{"lo": float(b.left), "hi": float(b.right), "actual": float(v)} for b, v in
                    pd.DataFrame({"b": pd.cut(p_test, np.linspace(0, 1, 11)), "y": y_test.values}).groupby("b", observed=True)["y"].mean().items()],
    "has_weather": bool(HAS_WEATHER),
    "test_auc": float(roc_auc_score(y_test, p_test)),
    "airline_names": df.drop_duplicates("airline_code").set_index("airline_code")["airline_name"].to_dict(),
    "defaults": {c: float(X_train[c].median()) for c in NUMERIC},
    "typical_by_origin": X_train.assign(origin=X_train["origin"]).groupby("origin")[
        ["origin_late_rate_prev7d", "origin_deps_same_hour"]].median().round(3).to_dict("index"),
    "top_destinations": TOP_DEST,
    "typical_by_airline": X_train.groupby("airline_code")["airline_late_rate_prev7d"].median().round(3).to_dict(),
}
# sanity check: our hand-made formula must give the same probability as scikit-learn
def manual(row):
    z = export["intercept"]
    for n in export["numeric"]:
        z += (row[n["name"]] - n["mean"]) / n["sd"] * n["coef"]
    for b in export["binary"]:
        z += row[b["name"]] * b["coef"]
    for c in export["categorical"]:
        z += c["levels"].get(str(row[c["name"]]), 0.0)
    return 1 / (1 + np.exp(-z))
chk = max(abs(manual(X_test.iloc[i]) - p_test[i]) for i in range(200))
print(f"Max difference between app formula and scikit-learn on 200 flights: {chk:.2e}")
with open(f"{MODEL}/model_for_app.json", "w") as f:
    json.dump(export, f, indent=1)
results = {"n_flights": len(df), "n_train": len(X_train), "n_test": len(X_test), "late_rate": float(y.mean()),
           "has_weather": bool(HAS_WEATHER), "best_threshold": BEST_T,
           "metrics": table.to_dict("records"), "comparison": comp.to_dict("records"),
           "odds": odds.to_dict("records"), "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
           "reference": ref, "calibration": cal.reset_index().rename(columns={"index": "bin"}).to_dict("records")}
with open(f"{MODEL}/results.json", "w") as f:
    json.dump(results, f, indent=1, default=float)
print("Saved model_for_app.json and results.json")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = os.path.join(NB_DIR, "02_model.ipynb")
ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": NB_DIR}})
nbf.write(nb, path)
print("saved", path)
