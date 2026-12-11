"""
Turn the output of build_dataset.py into the Excel workbook.

Usage:
    python make_excel.py <output_folder>      (the same folder given to build_dataset.py)
"""
import os
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = sys.argv[1]
sample, leak, cdx, meta = pd.read_pickle(os.path.join(OUT, "_excel_input.pkl"))
leak["flight_id"] = leak["flight_id"].astype(int)

F = "Arial"
BOLD = Font(name=F, bold=True)
NORMAL = Font(name=F)
TITLE = Font(name=F, bold=True, size=14)
HEAD_FILL = PatternFill("solid", fgColor="DDE7F3")
TARGET_FILL = PatternFill("solid", fgColor="FFF2CC")
LEAK_FILL = PatternFill("solid", fgColor="F8D7DA")
NEW_FILL = PatternFill("solid", fgColor="D9EAD3")
WRAP = Alignment(wrap_text=True, vertical="top")

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_list = ", ".join(MONTHS[m - 1] for m in meta["months"])
n_months = len(meta["months"])

wb = Workbook(write_only=True)


def cell(ws, v, font=NORMAL, fill=None, fmt=None, align=None):
    c = WriteOnlyCell(ws, value=v)
    c.font = font
    if fill:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if align:
        c.alignment = align
    return c


def text_rows(ws, rows):
    for r in rows:
        if r is None:
            ws.append([])
        elif isinstance(r, tuple):
            ws.append([cell(ws, r[0], r[1])])
        else:
            ws.append([cell(ws, r, align=Alignment(wrap_text=False))])


# ------------------------------------------------------------------ Read Me
ws = wb.create_sheet("Read Me")
ws.column_dimensions["A"].width = 130
status = ("All 12 months of 2024." if n_months == 12 else
          f"Months included so far: {month_list} 2024. The other months will be added when their files arrive; "
          "the layout stays the same.")
text_rows(ws, [
    ("US flights: will it arrive on time? (2024, 10 busiest airports)", TITLE),
    None,
    ("What is this?", BOLD),
    "Every US domestic flight from a big airline that departed from one of the 10 busiest US airports, with its",
    "arrival result. Goal for the project: predict is_late (1 = arrived 15+ minutes late, 0 = on time) with logistic regression.",
    None,
    ("Status", BOLD),
    status,
    "Weather columns: " + ("included (see Data Dictionary)." if meta["has_weather"]
                           else "not added yet. They will be added when the weather file arrives."),
    None,
    ("Where the data comes from", BOLD),
    "US Bureau of Transportation Statistics (BTS), 'Reporting Carrier On-Time Performance (1987-present)'.",
    "Airlines must report every flight to the US government, so this is the official record, not a survey.",
    "Download page: https://transtats.bts.gov/  (monthly files under https://transtats.bts.gov/PREZIP/)",
    None,
    ("Airports included (busiest by number of departures in the data)", BOLD),
    ", ".join(meta["top10"]),
    None,
    ("Sheets in this file", BOLD),
    "Flights sheet colours: yellow = target, green = calculated features added in Step 1.",
    "Summary            Row counts and % late by airline, airport, month, hour and day of week. Calculated live from the Flights sheet.",
    "Data Dictionary    What each column means, in plain English.",
    "Flights            The data you will model with. One row per flight. Yellow column = the answer (target).",
    "Leakage - DO NOT USE   Columns only known AFTER the flight (like departure delay). Great for understanding delays,",
    "                   but using them to predict would be cheating, because they give away the answer. Linked by flight_id.",
    "Cancelled & Diverted   Flights that never arrived normally. Left out of Flights because they have no arrival delay.",
    None,
    ("How the rows were chosen", BOLD),
    f"1. Started with {meta['raw_rows']:,} flights in the BTS files for {month_list} 2024 (all US airports).",
    f"2. Kept flights departing the 10 busiest airports: {meta['top10_rows']:,} flights.",
    f"3. Took out {meta['cancelled']:,} cancelled and {meta['diverted']:,} diverted flights: {meta['full_rows']:,} flights left.",
    (f"4. All {meta['full_rows']:,} fit in Excel, so the Flights sheet has every one of them."
     if meta["frac"] >= 1 else
     f"4. Excel can't comfortably hold them all, so the Flights sheet is a random sample of {meta['sample_rows']:,} "
     f"({meta['frac']:.1%} of each month, so every month keeps its fair share)."),
    "The full set is saved as CSV next to this file: flights_2024_top10_full.csv (and ..._leakage_full.csv, ..._cancelled_diverted.csv).",
    None,
    ("Step 1: calculated features (green columns)", BOLD),
    "We added 14 columns that are all known BEFORE the plane leaves the gate. In short:",
    "  Busyness: how many flights are scheduled in the same hour / day at the origin and destination.",
    "  Inbound plane: was the same aircraft late on its previous flight today? (Delays spread from flight to flight.)",
    "  Past performance: how late the origin airport and the airline ran over the previous 7 days (never today, to avoid peeking).",
    "  Calendar and clock: holiday, days to nearest holiday, red-eye, morning rush, evening rush, part of the day.",
    "  Exact definitions are in the Data Dictionary; % late for some of them is on the Summary sheet.",
    None,
    ("Important definitions", BOLD),
    "On time = arrived less than 15 minutes after the scheduled arrival time (early counts as on time). This is the official US definition.",
    "All times are LOCAL time at the airport, as printed on the ticket.",
])

# ------------------------------------------------------------------ Data Dictionary
cols = list(sample.columns)
col_letter = {c: get_column_letter(i + 1) for i, c in enumerate(cols)}
N = len(sample) + 1  # last data row in Flights

DICT = [
    ("flight_id", "ID", "Row number we added so you can link a flight to the Leakage sheet. Not a feature.", "Do not use"),
    ("flight_date", "Date", "Date of the flight (local).", "Use parts of it (month, day) instead of the raw date"),
    ("month", "Number 1-12", "Month of the flight. Holidays and summer storms change delays.", "Feature"),
    ("day_of_month", "Number 1-31", "Day of the month.", "Feature (weak)"),
    ("day_of_week", "Number 1-7", "1 = Monday ... 7 = Sunday.", "Feature"),
    ("day_name", "Text", "Same as day_of_week, but as a name (Mon, Tue...). Easier to read.", "Same info as day_of_week"),
    ("is_weekend", "1 / 0", "1 if Saturday or Sunday.", "Feature"),
    ("airline_code", "Text", "Two-letter airline code (e.g. DL = Delta). Some flights are run by a regional partner, e.g. SkyWest (OO) flying for United.", "Feature (category, needs one-hot encoding)"),
    ("airline_name", "Text", "Airline name for the code.", "Same info as airline_code"),
    ("flight_number", "Number", "Flight number. An identifier, not a meaningful number.", "Do not use"),
    ("origin", "Text", "Departure airport code (one of the 10 busiest).", "Feature (category)"),
    ("dest", "Text", "Arrival airport code. Many values, so you may want to group them.", "Feature (category)"),
    ("sched_dep_time", "hhmm", "Scheduled departure time, local, written as hhmm (e.g. 1435 = 2:35 pm).", "Use sched_dep_hour instead"),
    ("sched_dep_hour", "Number 0-23", "Hour of scheduled departure. Delays usually build up through the day.", "Feature (strong)"),
    ("sched_arr_hour", "Number 0-23", "Hour of scheduled arrival, local time at the destination.", "Feature"),
    ("sched_duration_min", "Minutes", "Planned gate-to-gate time from the schedule.", "Feature"),
    ("distance_miles", "Miles", "Distance between the two airports.", "Feature"),
    ("origin_deps_same_hour", "Count", "NEW (Step 1). Busyness: how many flights were scheduled to leave the origin airport in the same hour on that day (cancelled ones included, since the schedule is known in advance). More flights = more queueing for the runway.", "Feature"),
    ("dest_arrs_same_hour", "Count", "NEW (Step 1). Busyness at the destination: flights scheduled to land there in the same hour as this flight. Counts only flights in the BTS data (all US airports).", "Feature"),
    ("origin_deps_that_day", "Count", "NEW (Step 1). Total flights scheduled to leave the origin airport that day. Busy days (holidays, Fridays) put more strain on the airport.", "Feature"),
    ("has_inbound_flight", "1 / 0", "NEW (Step 1). 1 if the same plane (same tail number) flew INTO this airport earlier the same day. 0 = first flight of the day for this plane, or it arrived the night before.", "Feature"),
    ("inbound_arr_delay_min", "Minutes", "NEW (Step 1). How late this plane arrived on its previous flight that day. If the plane is late coming in, this flight usually leaves late too ('knock-on delay'). 0 when there was no earlier flight. Blank if the earlier flight was cancelled/diverted or the tail number is missing. Caution: only known once the inbound plane lands, so it suits a prediction made a little before departure, not at booking time.", "Feature (strong, see caution)"),
    ("inbound_sched_turn_min", "Minutes", "NEW (Step 1). Planned time between the plane's scheduled arrival on its previous flight and this flight's scheduled departure. Short turnarounds leave no room to catch up. Blank when there was no earlier flight that day.", "Feature"),
    ("origin_late_rate_prev7d", "0 to 1", "NEW (Step 1). Share of flights from this origin airport that arrived 15+ min late over the previous 7 days (today NOT included, so it never peeks at the answer). 0.25 = 25%. Blank on the first day of the data (no history yet).", "Feature"),
    ("airline_late_rate_prev7d", "0 to 1", "NEW (Step 1). Same idea for the airline, over all its US flights in the previous 7 days. Blank on the first day of the data.", "Feature"),
    ("is_holiday", "1 / 0", "NEW (Step 1). 1 if the flight date is a US federal holiday (e.g. 1 Jan, MLK Day 15 Jan, Thanksgiving, Christmas).", "Feature"),
    ("days_to_holiday", "Days", "NEW (Step 1). Days to the nearest federal holiday, before or after. Travel peaks a few days around holidays.", "Feature"),
    ("is_red_eye", "1 / 0", "NEW (Step 1). 1 if scheduled to leave between 22:00 and 05:59. Late-night flights usually face empty skies.", "Feature"),
    ("is_morning_rush", "1 / 0", "NEW (Step 1). 1 if scheduled to leave 06:00 to 08:59. First flights of the day start fresh, so they are rarely late.", "Feature"),
    ("is_evening_rush", "1 / 0", "NEW (Step 1). 1 if scheduled to leave 16:00 to 19:59, when the day's delays have piled up.", "Feature"),
    ("time_of_day", "Text", "NEW (Step 1). Departure hour grouped into 5 parts of the day. A simpler alternative to sched_dep_hour.", "Feature (category)"),
    ("temp_f", "deg F", "Temperature at the origin airport at the last hourly report before departure.", "Feature"),
    ("wind_knots", "Knots", "Wind speed at the origin airport (1 knot = 1.15 mph).", "Feature"),
    ("visibility_miles", "Miles", "How far you can see at the origin airport. Low = fog, snow or heavy rain.", "Feature"),
    ("precip_inches", "Inches", "Rain or melted snow in the past hour at the origin airport. 0.001 = just a trace.", "Feature"),
    ("arr_delay_min", "Minutes", "Minutes late at arrival. Negative = early. is_late is made from this.", "ANSWER: do not use as a feature"),
    ("is_late", "1 / 0", "TARGET. 1 if arr_delay_min is 15 or more, else 0.", "TARGET (what you predict)"),
]
LEAK_DICT = [
    ("LEAK_dep_delay_min", "Minutes", "How late the plane left the gate. Almost decides arrival delay by itself."),
    ("LEAK_taxi_out_min", "Minutes", "Time from leaving the gate to take-off."),
    ("LEAK_taxi_in_min", "Minutes", "Time from landing to reaching the gate."),
    ("LEAK_actual_duration_min", "Minutes", "Actual gate-to-gate time."),
    ("LEAK_air_time_min", "Minutes", "Time in the air."),
    ("LEAK_carrier_delay_min", "Minutes", "Delay caused by the airline (crew, maintenance...). Only filled when the flight was 15+ min late."),
    ("LEAK_weather_delay_min", "Minutes", "Delay caused by severe weather. Only filled when 15+ min late."),
    ("LEAK_nas_delay_min", "Minutes", "Delay caused by the air traffic system (congestion, air traffic control). Only filled when 15+ min late."),
    ("LEAK_security_delay_min", "Minutes", "Delay caused by security issues. Only filled when 15+ min late."),
    ("LEAK_late_aircraft_delay_min", "Minutes", "Delay because the plane arrived late from its previous flight. Only filled when 15+ min late."),
]

ws = wb.create_sheet("Data Dictionary")
for col, w in zip("ABCDE", [28, 14, 95, 38, 12]):
    ws.column_dimensions[col].width = w
ws.append([cell(ws, "Data Dictionary", TITLE)])
ws.append([cell(ws, "Sheet: Flights", BOLD)])
ws.append([cell(ws, h, BOLD, HEAD_FILL) for h in ["Column", "Type / unit", "What it means", "Use in the model?", "Column in sheet"]])
for name, typ, desc, use in DICT:
    if name not in col_letter:
        continue
    fill = TARGET_FILL if name == "is_late" else NEW_FILL if desc.startswith("NEW (Step 1)") else None
    ws.append([cell(ws, name, BOLD, fill), cell(ws, typ, fill=fill), cell(ws, desc, fill=fill, align=WRAP),
               cell(ws, use, fill=fill, align=WRAP), cell(ws, col_letter[name], fill=fill)])
ws.append([])
ws.append([cell(ws, "Sheet: Leakage - DO NOT USE   (known only after the flight; they reveal the answer)", BOLD)])
ws.append([cell(ws, h, BOLD, HEAD_FILL) for h in ["Column", "Type / unit", "What it means", "Use in the model?"]])
for name, typ, desc in LEAK_DICT:
    ws.append([cell(ws, name, BOLD, LEAK_FILL), cell(ws, typ), cell(ws, desc, align=WRAP),
               cell(ws, "NO. Leakage, for understanding only")])
ws.append([])
ws.append([cell(ws, "Missing values: delay-cause columns are blank when the flight was less than 15 min late. "
                    "Weather columns are blank when the airport sent no report within 90 minutes before departure.", align=WRAP)])

# ------------------------------------------------------------------ Summary (formulas on the Flights sheet)
ws = wb.create_sheet("Summary")
for col, w in zip("ABCDE", [34, 14, 14, 14, 3]):
    ws.column_dimensions[col].width = w
LATE = f"Flights!${col_letter['is_late']}$2:${col_letter['is_late']}${N}"
DELAY = f"Flights!${col_letter['arr_delay_min']}$2:${col_letter['arr_delay_min']}${N}"
row = [0]


def put(*cells):
    ws.append(list(cells))
    row[0] += 1


put(cell(ws, "Summary (calculated from the Flights sheet)", TITLE))
put(cell(ws, "Every number below is a live Excel formula reading the Flights sheet.", NORMAL))
put()
put(cell(ws, "Overall", BOLD, HEAD_FILL), cell(ws, "", fill=HEAD_FILL))
put(cell(ws, "Flights in Flights sheet"), cell(ws, f"=COUNT({LATE})", fmt="#,##0"))
put(cell(ws, "Late flights (15+ min)"), cell(ws, f"=SUM({LATE})", fmt="#,##0"))
put(cell(ws, "% late"), cell(ws, f"=SUM({LATE})/COUNT({LATE})", fmt="0.0%"))
put(cell(ws, "Average arrival delay (min, early = negative)"), cell(ws, f"=AVERAGE({DELAY})", fmt="0.0"))
put(cell(ws, "Cancelled flights (not in Flights sheet)"),
    cell(ws, f"=COUNTIF('Cancelled & Diverted'!$G:$G,\"Cancelled\")", fmt="#,##0"))
put(cell(ws, "Diverted flights (not in Flights sheet)"),
    cell(ws, f"=COUNTIF('Cancelled & Diverted'!$G:$G,\"Diverted\")", fmt="#,##0"))
put()


def table(title, key_col, keys, labels=None, key_fmt=None):
    rng = f"Flights!${col_letter[key_col]}$2:${col_letter[key_col]}${N}"
    put(cell(ws, title, BOLD))
    put(*[cell(ws, h, BOLD, HEAD_FILL) for h in [key_col, "Flights", "Late", "% late"]])
    for i, k in enumerate(keys):
        r = row[0] + 1
        lab = labels[i] if labels else None
        put(cell(ws, k if lab is None else lab, fmt=key_fmt),
            cell(ws, f"=COUNTIF({rng},{k if isinstance(k, (int, float)) else chr(34) + str(k) + chr(34)})", fmt="#,##0"),
            cell(ws, f"=SUMIF({rng},{k if isinstance(k, (int, float)) else chr(34) + str(k) + chr(34)},{LATE})", fmt="#,##0"),
            cell(ws, f"=IF(B{r}=0,\"no data yet\",C{r}/B{r})", fmt="0.0%"))
    put()


airlines = sample.groupby(["airline_code", "airline_name"]).size().sort_values(ascending=False)
table("% late by airline", "airline_code", [a for a, _ in airlines.index],
      labels=[f"{a}  {n}" for a, n in airlines.index])
table("% late by departure airport", "origin", sample["origin"].value_counts().index.tolist())
table("% late by month", "month", list(range(1, 13)), labels=MONTHS)
table("% late by scheduled departure hour", "sched_dep_hour", list(range(24)),
      labels=[f"{h:02d}:00 - {h:02d}:59" for h in range(24)])
table("% late by day of week", "day_of_week", list(range(1, 8)),
      labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
table("% late by part of the day (Step 1)", "time_of_day",
      ["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)", "Evening (17-20)", "Late (21-23)"])
table("% late on holidays (Step 1)", "is_holiday", [0, 1], labels=["Normal day", "Federal holiday"])


def bucket_table(title, key_col, buckets):
    rng = f"Flights!${col_letter[key_col]}$2:${col_letter[key_col]}${N}"
    put(cell(ws, title, BOLD))
    put(*[cell(ws, h, BOLD, HEAD_FILL) for h in [key_col, "Flights", "Late", "% late"]])
    for label, lo, hi in buckets:
        r = row[0] + 1
        crit = f'{rng},">{lo}",{rng},"<={hi}"'
        put(cell(ws, label), cell(ws, f"=COUNTIFS({crit})", fmt="#,##0"),
            cell(ws, f"=SUMIFS({LATE},{crit})", fmt="#,##0"),
            cell(ws, f'=IF(B{r}=0,"no data yet",C{r}/B{r})', fmt="0.0%"))
    put()


bucket_table("% late by how late the plane came in (Step 1)", "inbound_arr_delay_min",
             [("On time or early, or first flight (<= 0)", -100000, 0), ("1 to 15 min late", 0, 15),
              ("16 to 60 min late", 15, 60), ("More than 60 min late", 60, 100000)])
bucket_table("% late by busyness: departures in the same hour (Step 1)", "origin_deps_same_hour",
             [("Up to 20", -1, 20), ("21 to 40", 20, 40), ("41 to 60", 40, 60), ("More than 60", 60, 100000)])
put(cell(ws, "Inbound delay table: flights with a blank inbound delay (about 0.5%) are not counted.", NORMAL))
put(cell(ws, "Note: for airlines, the label shows the code and name; the formula matches on the code.", NORMAL))

# ------------------------------------------------------------------ Flights
ws = wb.create_sheet("Flights")
ws.freeze_panes = "B2"
for i, c in enumerate(cols):
    ws.column_dimensions[get_column_letter(i + 1)].width = max(11, len(c) + 3)
ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{N}"
NEW_COLS = {d[0] for d in DICT if d[2].startswith("NEW (Step 1)")}
ws.append([cell(ws, c, BOLD, TARGET_FILL if c == "is_late" else NEW_FILL if c in NEW_COLS else HEAD_FILL) for c in cols])
date_i = cols.index("flight_date")
for rec in sample.itertuples(index=False):
    vals = list(rec)
    vals = [None if (isinstance(v, float) and v != v) else v for v in vals]
    vals[date_i] = cell(ws, vals[date_i].to_pydatetime(), fmt="yyyy-mm-dd")
    ws.append(vals)

# ------------------------------------------------------------------ Leakage
ws = wb.create_sheet("Leakage - DO NOT USE")
ws.freeze_panes = "B3"
lcols = list(leak.columns)
for i, c in enumerate(lcols):
    ws.column_dimensions[get_column_letter(i + 1)].width = max(11, len(c) + 3)
ws.append([cell(ws, "These columns are only known AFTER the flight. Do NOT use them to predict is_late. "
                    "Join to Flights with flight_id.", Font(name=F, bold=True, color="9C0006"))])
ws.append([cell(ws, c, BOLD, LEAK_FILL) for c in lcols])
for rec in leak.itertuples(index=False):
    ws.append([None if (isinstance(v, float) and v != v) else v for v in rec])

# ------------------------------------------------------------------ Cancelled & Diverted
ws = wb.create_sheet("Cancelled & Diverted")
ws.freeze_panes = "A2"
ccols = list(cdx.columns)
for i, c in enumerate(ccols):
    ws.column_dimensions[get_column_letter(i + 1)].width = max(12, len(c) + 3)
ws.append([cell(ws, c, BOLD, HEAD_FILL) for c in ccols])
for rec in cdx.itertuples(index=False):
    vals = [None if (isinstance(v, float) and v != v) else v for v in rec]
    vals[0] = cell(ws, vals[0].to_pydatetime(), fmt="yyyy-mm-dd")
    ws.append(vals)

path = os.path.join(OUT, "US_Flights_2024_OnTime_Top10_Airports.xlsx")
wb.save(path)
print("saved", path)
