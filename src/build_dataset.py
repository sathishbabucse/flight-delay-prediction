"""
Build the US flight on-time arrival dataset (2024) for a logistic regression project.

Source:  US Bureau of Transportation Statistics (BTS), "Reporting Carrier On-Time Performance (1987-present)"
         monthly files: https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_<M>.zip
Weather: (optional) Iowa Environmental Mesonet ASOS archive (NOAA airport weather stations), hourly METAR reports
         https://mesonet.agron.iastate.edu/request/download.phtml

Usage:
    python build_dataset.py <raw_folder> <output_folder>

<raw_folder> holds the monthly BTS zips (any names ending in .zip) and, optionally, the weather
file (a .csv or .txt whose first line starts with "station,valid").
Whatever months are present get used; add more zips and run again.
"""
import glob
import os
import sys
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SAMPLE_TARGET = 200_000  # rows in the Excel sample (Excel's hard limit is 1,048,576)
SEED = 42

USE = ["FlightDate", "Month", "DayofMonth", "DayOfWeek", "Reporting_Airline", "Flight_Number_Reporting_Airline",
       "Tail_Number", "Origin", "OriginCityName", "Dest", "DestCityName", "CRSDepTime", "CRSArrTime",
       "CRSElapsedTime", "Distance", "Cancelled", "CancellationCode", "Diverted",
       "ArrDelay", "ArrDel15", "DepDelay", "TaxiOut", "TaxiIn", "ActualElapsedTime", "AirTime",
       "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]

AIRLINES = {"AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue Airways", "DL": "Delta Air Lines",
            "F9": "Frontier Airlines", "G4": "Allegiant Air", "HA": "Hawaiian Airlines", "MQ": "Envoy Air",
            "NK": "Spirit Airlines", "OH": "PSA Airlines", "OO": "SkyWest Airlines", "UA": "United Airlines",
            "WN": "Southwest Airlines", "YX": "Republic Airways", "9E": "Endeavor Air", "YV": "Mesa Airlines",
            "QX": "Horizon Air", "ZW": "Air Wisconsin", "C5": "CommuteAir", "G7": "GoJet Airlines",
            "PT": "Piedmont Airlines"}

# Local time zone of airports we may need weather for (BTS times are local; weather is in UTC)
AIRPORT_TZ = {"ATL": "America/New_York", "CLT": "America/New_York", "MCO": "America/New_York",
              "MIA": "America/New_York", "JFK": "America/New_York", "LGA": "America/New_York",
              "EWR": "America/New_York", "BOS": "America/New_York", "DCA": "America/New_York",
              "DTW": "America/Detroit", "DFW": "America/Chicago", "ORD": "America/Chicago",
              "IAH": "America/Chicago", "MSP": "America/Chicago", "DEN": "America/Denver",
              "SLC": "America/Denver", "PHX": "America/Phoenix", "LAX": "America/Los_Angeles",
              "LAS": "America/Los_Angeles", "SFO": "America/Los_Angeles", "SEA": "America/Los_Angeles"}

DOW = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
CANCEL = {"A": "Airline", "B": "Weather", "C": "Air traffic system (NAS)", "D": "Security"}


def read_bts():
    parts = []
    for z in sorted(glob.glob(os.path.join(RAW, "*.zip"))):
        with zipfile.ZipFile(z) as zf:
            name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(name) as f:
                parts.append(pd.read_csv(f, usecols=USE, dtype={"CancellationCode": str, "Tail_Number": str}))
        print("read", z, len(parts[-1]))
    return pd.concat(parts, ignore_index=True)


def read_weather():
    for p in glob.glob(os.path.join(RAW, "*.csv")) + glob.glob(os.path.join(RAW, "*.txt")):
        with open(p, encoding="utf-8", errors="ignore") as f:
            head = f.readline()
        if head.startswith("station,valid"):
            w = pd.read_csv(p, na_values=["M"], low_memory=False)
            w["p01i"] = w["p01i"].replace("T", 0.001)  # T = trace amount of rain
            for c in ["tmpf", "sknt", "vsby", "p01i"]:
                w[c] = pd.to_numeric(w[c], errors="coerce")
            w["valid"] = pd.to_datetime(w["valid"], utc=True).astype("datetime64[ns, UTC]")
            print("weather file", p, len(w))
            return w
    return None


# US federal holidays 2024 (plus the big travel days around Thanksgiving and Christmas are caught by days_to_holiday)
HOLIDAYS_2024 = pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04",
                                "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25",
                                "2025-01-01", "2023-12-25"])


def past_late_rate(raw_ok, key, days=7):
    """Late rate for each (key, date) over the previous `days` days, NOT counting that date."""
    daily = raw_ok.groupby([key, "_date"]).agg(n=("_late", "size"), late=("_late", "sum"))
    all_dates = pd.date_range(raw_ok["_date"].min(), raw_ok["_date"].max())
    res = []
    for k, g in daily.groupby(level=0):
        g = g.droplevel(0).reindex(all_dates, fill_value=0)
        roll = g.rolling(days, min_periods=1).sum().shift(1)  # shift(1): only earlier days
        rate = (roll["late"] / roll["n"]).where(roll["n"] > 0)
        res.append(pd.DataFrame({key: k, "_date": all_dates, "rate": rate.values}))
    return pd.concat(res)


def add_features(raw):
    """Extra columns, all known before the plane leaves the gate. Returns a frame indexed like raw."""
    r = raw.copy()
    r["_date"] = pd.to_datetime(r["FlightDate"])
    r["_dep_hour"] = (r["CRSDepTime"] // 100) % 24
    r["_arr_hour"] = (r["CRSArrTime"] // 100) % 24
    f = pd.DataFrame(index=r.index)

    # 1) Busyness: flights SCHEDULED in the same hour (cancelled ones too, the schedule is known in advance)
    f["origin_deps_same_hour"] = r.groupby(["Origin", "_date", "_dep_hour"])["CRSDepTime"].transform("size")
    f["dest_arrs_same_hour"] = r.groupby(["Dest", "_date", "_arr_hour"])["CRSArrTime"].transform("size")
    f["origin_deps_that_day"] = r.groupby(["Origin", "_date"])["CRSDepTime"].transform("size")

    # 2) Inbound plane: the same aircraft (tail number) on its previous flight that day
    t = r[r["Tail_Number"].notna()].sort_values(["Tail_Number", "_date", "CRSDepTime"])
    g = t.groupby(["Tail_Number", "_date"])
    prev_dest = g["Dest"].shift(1)
    prev_arr = g["ArrDelay"].shift(1)
    prev_sched_arr = g["CRSArrTime"].shift(1)
    prev_ok = (g["Cancelled"].shift(1) == 0) & (g["Diverted"].shift(1) == 0)
    has_in = prev_dest.notna() & (prev_dest == t["Origin"])
    f["has_inbound_flight"] = 0
    f.loc[t.index, "has_inbound_flight"] = has_in.astype(int)
    f["inbound_arr_delay_min"] = 0.0  # first flight of the day: nothing to inherit
    f.loc[t.index[has_in & prev_ok], "inbound_arr_delay_min"] = prev_arr[has_in & prev_ok]
    f.loc[t.index[has_in & ~prev_ok], "inbound_arr_delay_min"] = np.nan  # inbound cancelled/diverted
    f.loc[r.index[r["Tail_Number"].isna()], "inbound_arr_delay_min"] = np.nan  # no tail number reported
    to_min = lambda hhmm: (hhmm // 100) * 60 + hhmm % 100
    turn = to_min(t["CRSDepTime"]) - to_min(prev_sched_arr)
    f["inbound_sched_turn_min"] = np.nan
    f.loc[t.index[has_in], "inbound_sched_turn_min"] = turn[has_in].where(turn[has_in] >= 0)

    # 3) Past late rates (previous 7 days only, so no peeking at the answer)
    ok = r[(r["Cancelled"] == 0) & (r["Diverted"] == 0)].copy()
    ok["_late"] = (ok["ArrDelay"] >= 15).astype(int)
    o = past_late_rate(ok, "Origin").rename(columns={"rate": "origin_late_rate_prev7d"})
    a = past_late_rate(ok, "Reporting_Airline").rename(columns={"rate": "airline_late_rate_prev7d"})
    f["origin_late_rate_prev7d"] = r[["Origin", "_date"]].merge(o, how="left", on=["Origin", "_date"])[
        "origin_late_rate_prev7d"].values
    f["airline_late_rate_prev7d"] = r[["Reporting_Airline", "_date"]].merge(
        a, how="left", on=["Reporting_Airline", "_date"])["airline_late_rate_prev7d"].values

    # 4) Calendar and time-of-day flags
    f["is_holiday"] = r["_date"].isin(HOLIDAYS_2024).astype(int)
    diffs = np.abs(r["_date"].values[:, None] - HOLIDAYS_2024.values[None, :]).min(axis=1)
    f["days_to_holiday"] = (diffs / np.timedelta64(1, "D")).astype(int)
    h = r["_dep_hour"]
    f["is_red_eye"] = ((h >= 22) | (h <= 5)).astype(int)
    f["is_morning_rush"] = h.between(6, 8).astype(int)
    f["is_evening_rush"] = h.between(16, 19).astype(int)
    f["time_of_day"] = pd.cut(h, bins=[-1, 5, 11, 16, 20, 23],
                              labels=["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)",
                                      "Evening (17-20)", "Late (21-23)"]).astype(str)
    return f


def main():
    raw = read_bts()
    months = sorted(raw["Month"].unique())
    top10 = raw["Origin"].value_counts().head(10).index.tolist()
    print("top 10 origins:", top10)
    feats = add_features(raw)  # uses ALL airports (e.g. the inbound plane may come from anywhere)
    df = raw[raw["Origin"].isin(top10)].copy()

    # ---- cancelled / diverted flights: kept apart, they have no arrival delay ----
    cd = df[(df["Cancelled"] == 1) | (df["Diverted"] == 1)]
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)].copy()

    # ---- features you know BEFORE the flight ----
    out = pd.DataFrame({
        "flight_date": pd.to_datetime(df["FlightDate"]),
        "month": df["Month"],
        "day_of_month": df["DayofMonth"],
        "day_of_week": df["DayOfWeek"],
        "day_name": df["DayOfWeek"].map(DOW),
        "is_weekend": df["DayOfWeek"].isin([6, 7]).astype(int),
        "airline_code": df["Reporting_Airline"],
        "airline_name": df["Reporting_Airline"].map(AIRLINES).fillna(df["Reporting_Airline"]),
        "flight_number": df["Flight_Number_Reporting_Airline"],
        "origin": df["Origin"],
        "dest": df["Dest"],
        "sched_dep_time": df["CRSDepTime"],
        "sched_dep_hour": (df["CRSDepTime"] // 100) % 24,
        "sched_arr_hour": (df["CRSArrTime"] // 100) % 24,
        "sched_duration_min": df["CRSElapsedTime"],
        "distance_miles": df["Distance"],
    })

    out = out.join(feats.loc[df.index])

    # ---- weather at origin, latest hourly report at or before scheduled departure ----
    w = read_weather()
    wcols = ["temp_f", "wind_knots", "visibility_miles", "precip_inches"]
    if w is not None:
        w = w.rename(columns={"tmpf": "temp_f", "sknt": "wind_knots", "vsby": "visibility_miles", "p01i": "precip_inches"})
        w["station"] = w["station"].str.upper().str[-3:]
        local = out["flight_date"] + pd.to_timedelta(out["sched_dep_time"] // 100 % 24, "h") \
            + pd.to_timedelta(out["sched_dep_time"] % 100, "min")
        out["_dep_utc"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        for ap in top10:
            m = out["origin"] == ap
            if ap in AIRPORT_TZ:
                out.loc[m, "_dep_utc"] = local[m].astype("datetime64[ns]").dt.tz_localize(AIRPORT_TZ[ap], ambiguous="NaT",
                                                                 nonexistent="shift_forward").dt.tz_convert("UTC")
        out["_row"] = np.arange(len(out))
        pieces = []
        for ap, g in out[out["_dep_utc"].notna()].groupby("origin"):
            ws = w[w["station"] == ap].sort_values("valid")[["valid"] + wcols]
            g = g.sort_values("_dep_utc")
            if len(ws):
                g = pd.merge_asof(g, ws, left_on="_dep_utc", right_on="valid", direction="backward",
                                  tolerance=pd.Timedelta("90min")).drop(columns="valid")
            pieces.append(g)
        rest = out[out["_dep_utc"].isna()]
        out = pd.concat(pieces + [rest]).sort_values("_row").drop(columns=["_row", "_dep_utc"])
        for c in wcols:
            if c not in out:
                out[c] = np.nan
    has_weather = w is not None

    # ---- target ----
    out.index = df.index  # weather join above may reset the index; rows are still in df order
    out["arr_delay_min"] = df["ArrDelay"]
    out["is_late"] = (out["arr_delay_min"] >= 15).astype(int)

    # ---- leakage columns (known only AFTER the flight) ----
    leak = pd.DataFrame({
        "LEAK_dep_delay_min": df["DepDelay"], "LEAK_taxi_out_min": df["TaxiOut"], "LEAK_taxi_in_min": df["TaxiIn"],
        "LEAK_actual_duration_min": df["ActualElapsedTime"], "LEAK_air_time_min": df["AirTime"],
        "LEAK_carrier_delay_min": df["CarrierDelay"], "LEAK_weather_delay_min": df["WeatherDelay"],
        "LEAK_nas_delay_min": df["NASDelay"], "LEAK_security_delay_min": df["SecurityDelay"],
        "LEAK_late_aircraft_delay_min": df["LateAircraftDelay"]})

    out = out.sort_values(["flight_date", "origin", "sched_dep_time", "airline_code", "flight_number"])
    out.insert(0, "flight_id", np.arange(1, len(out) + 1))
    leak = leak.loc[out.index]
    leak.insert(0, "flight_id", out["flight_id"].values)
    out = out.reset_index(drop=True)
    leak = leak.reset_index(drop=True)

    # ---- full extract as CSV ----
    out.to_csv(os.path.join(OUT, "flights_2024_top10_full.csv"), index=False, date_format="%Y-%m-%d")
    leak.to_csv(os.path.join(OUT, "flights_2024_top10_leakage_full.csv"), index=False)

    # ---- sample for Excel, stratified by month ----
    frac = min(1.0, SAMPLE_TARGET / len(out))
    sample = (out.groupby("month", group_keys=False).sample(frac=frac, random_state=SEED)
              .sort_values("flight_id"))
    leak_s = leak[leak["flight_id"].isin(sample["flight_id"])]

    cdx = pd.DataFrame({
        "flight_date": pd.to_datetime(cd["FlightDate"]), "airline_code": cd["Reporting_Airline"],
        "flight_number": cd["Flight_Number_Reporting_Airline"], "origin": cd["Origin"], "dest": cd["Dest"],
        "sched_dep_time": cd["CRSDepTime"],
        "status": np.where(cd["Cancelled"] == 1, "Cancelled", "Diverted"),
        "cancel_reason": cd["CancellationCode"].map(CANCEL)})
    cdx.to_csv(os.path.join(OUT, "flights_2024_top10_cancelled_diverted.csv"), index=False, date_format="%Y-%m-%d")

    meta = dict(months=months, top10=top10, raw_rows=len(raw), top10_rows=len(df) + len(cd),
                cancelled=int((cd["Cancelled"] == 1).sum()), diverted=int((cd["Diverted"] == 1).sum()),
                full_rows=len(out), sample_rows=len(sample), frac=frac, has_weather=has_weather,
                weather_missing=(out["temp_f"].isna().mean() if has_weather else None))
    pd.to_pickle((sample, leak_s, cdx, meta), os.path.join(OUT, "_excel_input.pkl"))
    print(meta)


if __name__ == "__main__":
    main()
