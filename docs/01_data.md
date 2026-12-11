# 1. The question and the data

**Question:** given what we know shortly before a flight departs, will it arrive on time or late?

**Target (what we predict):** `is_late` = 1 if the flight arrived **15 or more minutes** after its scheduled time,
otherwise 0. Fifteen minutes is the official US definition of a late flight.

## Source

US Bureau of Transportation Statistics (BTS), **Reporting Carrier On-Time Performance (1987-present)**.
Every large US airline must report every domestic flight to the government, so this is the official record.

* Monthly download: `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip`
* One row per flight, 110 columns (dates, airline, airports, scheduled and actual times, delays, delay causes, diversions).

## What we kept

| Step | Flights |
|---|---:|
| All US flights in the January 2024 file | 547,271 |
| Departing the 10 busiest airports (by departures in the file) | 182,489 |
| Minus 5,798 cancelled and 549 diverted flights (they never arrive normally, so have no arrival delay) | **176,142** |

The 10 airports: ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, MCO, LGA. Of the 176,142 flights, **25.0% were late**.

Cancelled and diverted flights are saved separately in `data/flights_2024_01_top10_cancelled_diverted.csv`.

## Leakage: the trap we avoided

Some BTS columns are only known **after** the flight: departure delay, taxi times, actual flight time, and the
minutes of delay blamed on the airline, weather, air traffic control, security or a late aircraft.
They explain delays very well, but using them to predict lateness would be cheating, because they already contain
the answer. This is called **leakage**.

They are kept in `data/flights_2024_01_top10_leakage.csv.gz` (joined by `flight_id`) for study only, and never used
as model inputs.

## Code

`src/build_dataset.py` reads the monthly zip(s), finds the 10 busiest departure airports, splits off cancelled and
diverted flights, builds the features (next page) and writes the CSVs:

```python
raw = read_bts()                                             # every zip in the raw folder
top10 = raw["Origin"].value_counts().head(10).index.tolist()  # 10 busiest departure airports
feats = add_features(raw)                                    # uses ALL airports (the incoming plane may come from anywhere)
df = raw[raw["Origin"].isin(top10)].copy()
cd = df[(df["Cancelled"] == 1) | (df["Diverted"] == 1)]      # kept apart
df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].copy()
...
out["arr_delay_min"] = df["ArrDelay"]
out["is_late"] = (out["arr_delay_min"] >= 15).astype(int)   # the target
```

Next: [2. Calculated features and weather](02_features.md)
