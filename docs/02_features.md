# 2. Calculated features and weather

A **feature** is an input column for the model. Every feature below is known **before the plane leaves the gate**.

## Basic columns (straight from BTS)

| Column | Meaning |
|---|---|
| `month`, `day_of_month`, `day_of_week`, `day_name`, `is_weekend` | Calendar of the flight |
| `airline_code`, `airline_name` | Airline (regional partners such as SkyWest `OO` appear under their own code) |
| `origin`, `dest` | Departure and arrival airport |
| `sched_dep_time`, `sched_dep_hour`, `sched_arr_hour` | Scheduled times (local) |
| `sched_duration_min`, `distance_miles` | Planned gate-to-gate time and distance |

## Step 1: calculated columns

| Column | How it is calculated | Why it might predict lateness |
|---|---|---|
| `origin_deps_same_hour` | Flights scheduled to leave the origin in the same hour that day (cancelled ones included, the schedule is known in advance) | Busy hours mean queues for the runway |
| `dest_arrs_same_hour` | Flights scheduled to land at the destination in the same hour | Busy arrival airports hold planes |
| `origin_deps_that_day` | Flights scheduled from the origin that day | Strain on busy days |
| `has_inbound_flight` | 1 if the same aircraft (tail number) flew into this airport earlier that day | First flights of the day start fresh |
| `inbound_arr_delay_min` | How late that aircraft arrived on its previous flight (0 if first flight) | Knock-on delay: a late plane leaves late |
| `inbound_sched_turn_min` | Scheduled time between the previous arrival and this departure | Short turnarounds leave no buffer |
| `origin_late_rate_prev7d` | Share of the origin airport's flights that were 15+ min late over the **previous 7 days** (today excluded) | Bad spells (storms, staffing) last for days |
| `airline_late_rate_prev7d` | Same for the airline, over all its US flights | Same idea |
| `is_holiday`, `days_to_holiday` | US federal holiday, and distance to the nearest one | Holiday travel peaks |
| `is_red_eye`, `is_morning_rush`, `is_evening_rush`, `time_of_day` | Departure hour flags and 5 parts of the day | Delays build up through the day |

How the incoming plane is found (`add_features` in `src/build_dataset.py`):

```python
t = r[r["Tail_Number"].notna()].sort_values(["Tail_Number", "_date", "CRSDepTime"])
g = t.groupby(["Tail_Number", "_date"])
prev_dest = g["Dest"].shift(1)            # where the plane flew to on its previous trip that day
prev_arr = g["ArrDelay"].shift(1)         # how late it arrived there
has_in = prev_dest.notna() & (prev_dest == t["Origin"])
```

How the past late rate avoids peeking at today:

```python
roll = g.rolling(days, min_periods=1).sum().shift(1)   # shift(1): only earlier days
rate = (roll["late"] / roll["n"]).where(roll["n"] > 0)
```

> **Learning point:** the incoming plane's delay is only known once that plane lands, shortly before our flight.
> So the main model answers the question *at the gate*. A *booking-time* model without it is also trained (page 6).

## Step 2: weather at the departure airport

Hourly METAR reports from each airport's official weather station (NOAA ASOS), downloaded from the Iowa Environmental
Mesonet archive. For each flight, the scheduled departure (local time) is converted to UTC and matched to the **last
report at or before departure, within 90 minutes**:

```python
out.loc[m, "_dep_utc"] = local[m].dt.tz_localize(AIRPORT_TZ[ap], ...).dt.tz_convert("UTC")
g = pd.merge_asof(g, ws, left_on="_dep_utc", right_on="valid", direction="backward",
                  tolerance=pd.Timedelta("90min"))
```

| Column | Meaning |
|---|---|
| `temp_f` | Temperature, °F |
| `wind_knots` | Wind speed, knots (1 knot = 1.15 mph) |
| `visibility_miles` | Visibility, miles (low = fog, snow, heavy rain) |
| `precip_inches` | Rain or melted snow in the past hour (a "trace" is stored as 0.001) |

Only 0.6% of flights had no report within 90 minutes.

Next: [3. Exploring the data](03_exploration.md)
