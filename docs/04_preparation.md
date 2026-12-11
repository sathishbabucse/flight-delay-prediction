# 4. Preparing the data for the model

Code: [`notebooks/02_model.ipynb`](../notebooks/02_model.ipynb), Step 4 cells.

## 4a. Choosing the features

```python
NUMERIC  = ["inbound_arr_delay_min", "origin_late_rate_prev7d", "airline_late_rate_prev7d",
            "origin_deps_same_hour", "dest_arrs_same_hour", "distance_miles",
            "temp_f", "wind_knots", "visibility_miles", "precip_inches"]
BINARY   = ["is_holiday", "is_freezing"]
CATEGORY = ["airline_code", "origin", "dest_group", "time_of_day", "day_name", "turnaround_band"]
```

Left out, and why:

| Column | Reason |
|---|---|
| `arr_delay_min` | It *is* the answer |
| `flight_id`, `flight_number` | Labels, not information |
| `sched_duration_min` | Same information as distance (r = 0.97) |
| `is_weekend`, `has_inbound_flight` | Exact copies of `day_name` (Sat/Sun) and `turnaround_band` ("first flight"); exact copies make coefficients meaningless |
| `sched_dep_hour` | Replaced by `time_of_day` (the effect goes up then down) |
| `day_of_month`, `days_to_holiday` | In one month they mostly identify *which storm week* it was; weather captures that honestly |

## 4b. Helper columns

* **`dest_group`**: 272 destinations is too many categories (88 have fewer than 100 flights). We keep the 10 busiest
  (DEN, ATL, ORD, DFW, LAX, LAS, MCO, MIA, PHX, BOS) and group the rest as `Other`.
* **`turnaround_band`**: `first flight`, `up to 45 min`, `46-60 min`, `61-90 min`, `91-180 min`, `over 3 hours`, and
  `plane due after departure` (about 3,000 flights whose aircraft was *scheduled* to land after this flight's departure,
  usually an aircraft swap during a disruption; 92% of them were late).
* **`is_freezing`**: 1 at 32°F or below.

```python
d["turnaround_band"] = np.select(
    [d["has_inbound_flight"] == 0, t.isna(), t <= 45, t <= 60, t <= 90, t <= 180],
    ["first flight", "plane due after departure", "up to 45 min", "46-60 min", "61-90 min", "91-180 min"],
    "over 3 hours")
```

## 4c. Train/test split (80/20)

The model learns from 80% of flights and is tested on the other 20%, flights it has never seen. `stratify` keeps the
25% late share in both.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Training: 140,913 flights (25.0% late).  Test: 35,229 flights (25.0% late).
```

## 4d. Filling blanks and capping extremes (training values only)

| Column | Blank filled with | Cap |
|---|---|---|
| 7-day late rates (1 January has no history) | training average | |
| `inbound_arr_delay_min` (previous flight cancelled) | 0 | -60 to 300 min |
| weather (no report) | training median; rain 0 | wind 0 to 40 kn, rain 0 to 0.5 in |

Fill values come from the **training set only**, then are applied to both sets. Computing them on the test set would
leak information from the "future" flights.

## 4e. One-hot encoding and scaling

```python
REF_LEVELS = [X_train[c].mode()[0] for c in CATEGORY]   # most common category = reference
prep = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),                    # mean 0, standard deviation 1
    ("bin", "passthrough", BINARY),
    ("cat", OneHotEncoder(drop=REF_LEVELS, handle_unknown="ignore", sparse_output=False), CATEGORY),
])
```

* **One-hot encoding** turns `airline_code = DL` into a 0/1 column. One category per group is dropped as the
  **reference**: American (AA), ATL, destination Other, Morning, Monday, turnaround 61-90 min.
* **Scaling** puts distance (hundreds of miles) and rates (0 to 1) on the same footing.

Next: [5. The logistic regression](05_model.md)
