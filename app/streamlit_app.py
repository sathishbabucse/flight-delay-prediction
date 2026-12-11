"""
Flight delay predictor (Streamlit).

Runs the logistic regression trained in notebooks/02_model.ipynb. The model is stored as plain numbers in
model/model_for_app.json (scaler means/SDs, coefficients, categories), so the app needs no scikit-learn:
it does the same maths by hand: scale -> multiply by coefficients -> add up -> sigmoid.

Run locally:  streamlit run app/streamlit_app.py
"""
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
M = json.loads((ROOT / "model" / "model_for_app.json").read_text())

# The model was trained on January 2024 flights; the app predicts for the coming winter season.
DATE_MIN, DATE_MAX = dt.date(2026, 12, 1), dt.date(2027, 1, 31)
HOLIDAYS = {dt.date(2026, 12, 25), dt.date(2027, 1, 1), dt.date(2027, 1, 18)}  # Christmas, New Year, MLK Day
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LABEL = {"inbound_arr_delay_min": "Incoming plane delay", "origin_late_rate_prev7d": "Airport's recent week",
         "airline_late_rate_prev7d": "Airline's recent week", "origin_deps_same_hour": "Airport busyness",
         "dest_arrs_same_hour": "Destination busyness", "distance_miles": "Distance", "temp_f": "Temperature",
         "wind_knots": "Wind", "visibility_miles": "Visibility", "precip_inches": "Rain / snow",
         "is_holiday": "Holiday", "is_freezing": "Freezing", "airline_code": "Airline", "origin": "Airport",
         "time_of_day": "Time of day", "dest_group": "Destination", "day_name": "Day of week", "turnaround_band": "Turnaround"}
CATS = {c["name"]: c for c in M["categorical"]}


def time_of_day(hour):
    if hour <= 5:
        return "Night (0-5)"
    if hour <= 11:
        return "Morning (6-11)"
    if hour <= 16:
        return "Afternoon (12-16)"
    if hour <= 20:
        return "Evening (17-20)"
    return "Late (21-23)"


def turnaround_band(first_flight, minutes):
    if first_flight:
        return "first flight"
    for limit, name in [(45, "up to 45 min"), (60, "46-60 min"), (90, "61-90 min"), (180, "91-180 min")]:
        if minutes <= limit:
            return name
    return "over 3 hours"


def predict(x):
    """Return probability and each input's contribution to the score (log-odds)."""
    z, parts = M["intercept"], []
    for n in M["numeric"]:
        v = x[n["name"]]
        if n.get("cap"):
            v = min(max(v, n["cap"][0]), n["cap"][1])
        t = (v - n["mean"]) / n["sd"] * n["coef"]
        z += t
        parts.append((LABEL.get(n["name"], n["name"]), t))
    for b in M["binary"]:
        t = x.get(b["name"], 0) * b["coef"]
        z += t
        if t:
            parts.append((LABEL.get(b["name"], b["name"]), t))
    for c in M["categorical"]:
        t = c["levels"].get(str(x[c["name"]]), 0.0)
        z += t
        parts.append((f"{LABEL[c['name']]}: {x[c['name']]}", t))
    return 1 / (1 + math.exp(-z)), parts


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Flight delay predictor", page_icon="✈️", layout="wide")
st.title("Will this flight arrive on time?")
st.caption("Logistic regression trained on official US flight records (BTS, January 2024, flights from the 10 busiest "
           "US airports" + (", with hourly weather" if M["has_weather"] else "") + "). Pick a date from December 2026 "
           "to January 2027: winter months like the training data, though airline schedules and performance may have "
           "changed since 2024. For learning only.")

left, right = st.columns([1, 1.1], gap="large")
with left:
    st.subheader("The flight")
    c1, c2 = st.columns(2)
    airlines = sorted(CATS["airline_code"]["levels"], key=lambda a: M["airline_names"].get(a, a))
    airline = c1.selectbox("Airline", airlines, index=airlines.index("WN") if "WN" in airlines else 0,
                           format_func=lambda a: f"{M['airline_names'].get(a, a)} ({a})")
    today = dt.date.today()
    date = c2.date_input("Date", min(max(today, DATE_MIN), DATE_MAX), min_value=DATE_MIN, max_value=DATE_MAX)
    origins = sorted(CATS["origin"]["levels"])
    origin = c1.selectbox("From (airport)", origins)
    dests = sorted(M["top_destinations"]) + ["Other"]
    dest = c2.selectbox("To (airport)", dests, index=len(dests) - 1,
                        format_func=lambda d: "Another airport" if d == "Other" else d,
                        help="The model knows the 10 busiest destinations; every other airport counts as 'Another airport'.")
    if dest == origin:
        st.warning("Departure and destination are the same airport. Pick a different destination.")
    dep = c1.time_input("Scheduled departure", dt.time(10, 30), step=300)

    st.subheader("The plane coming in")
    first = st.checkbox("First flight of the day for this plane")
    inbound = st.slider("How late is the incoming plane? (minutes, negative = early)", -30, 300, 0, 5, disabled=first)
    turn = st.slider("Planned turnaround time (minutes)", 20, 300, 60, 5, disabled=first)

    st.subheader("Recent performance")
    orate = st.slider("Departure airport: % of flights late in the last 7 days", 5, 60,
                      round(M["defaults"]["origin_late_rate_prev7d"] * 100))
    arate = st.slider("Airline: % of flights late in the last 7 days", 5, 50,
                      round(M["defaults"]["airline_late_rate_prev7d"] * 100))

    if M["has_weather"]:
        st.subheader("Weather at departure")
        w1, w2 = st.columns(2)
        temp = w1.slider("Temperature (°F)", -10, 105, 50)
        wind = w2.slider("Wind (knots)", 0, 40, 8)
        vis = w1.slider("Visibility (miles)", 0.0, 10.0, 10.0, 0.25)
        rain = w2.slider("Rain / snow in the last hour (inches)", 0.0, 0.5, 0.0, 0.01)

    with st.expander("More details (busyness, distance)"):
        deps = st.slider("Departures at the airport in that hour", 5, 90, int(M["defaults"]["origin_deps_same_hour"]))
        arrs = st.slider("Arrivals at the destination in that hour", 1, 90, int(M["defaults"]["dest_arrs_same_hour"]))
        dist = st.slider("Distance (miles)", 100, 2800, int(round(M["defaults"]["distance_miles"] / 50) * 50), 50)

x = {
    "inbound_arr_delay_min": 0 if first else inbound,
    "origin_late_rate_prev7d": orate / 100, "airline_late_rate_prev7d": arate / 100,
    "origin_deps_same_hour": deps, "dest_arrs_same_hour": arrs, "distance_miles": dist,
    "is_holiday": int(date in HOLIDAYS), "airline_code": airline, "origin": origin, "dest_group": dest,
    "time_of_day": time_of_day(dep.hour), "day_name": DAYS[date.weekday()],
    "turnaround_band": turnaround_band(first, turn),
}
if M["has_weather"]:
    x.update({"temp_f": temp, "wind_knots": wind, "visibility_miles": vis, "precip_inches": rain,
              "is_freezing": int(temp <= 32)})

p, parts = predict(x)
thr = M["threshold"]
if p >= thr:
    verdict, colour = "Likely LATE", "#d9480f"
elif p >= thr - 0.15:
    verdict, colour = "Some risk", "#b7791f"
else:
    verdict, colour = "Likely ON TIME", "#0a8f6a"
band = next((b for b in M["calibration"] if b["lo"] <= p <= b["hi"]), None)

with right:
    to = "another airport" if dest == "Other" else dest
    st.subheader(f"{M['airline_names'].get(airline, airline)}, {origin} to {to}, {x['day_name']} {date:%d %b %Y} at {dep:%H:%M}")
    k1, k2 = st.columns(2)
    k1.metric("Risk score (0-100)", f"{p * 100:.0f}")
    k2.markdown(f"<div style='font-size:1.9rem;font-weight:700;color:{colour};padding-top:1.4rem'>{verdict}</div>",
                unsafe_allow_html=True)
    st.progress(min(max(p, 0.0), 1.0))
    if band:
        st.write(f"In testing, flights with a score between {band['lo'] * 100:.0f} and {band['hi'] * 100:.0f} were "
                 f"actually late **{band['actual']:.0%}** of the time. The model calls a flight late from a score of "
                 f"{thr * 100:.0f}.")

    st.markdown("**What moved the score**  \nPositive = pushes towards late; negative = towards on time. "
                "Compared with a typical flight.")
    top = sorted([q for q in parts if abs(q[1]) > 0.02], key=lambda q: -abs(q[1]))[:8]
    if top:
        df = pd.DataFrame(top, columns=["factor", "effect on score (log-odds)"]).set_index("factor")
        st.bar_chart(df, horizontal=True, color="#257de0")
    else:
        st.write("Everything is close to a typical flight.")

    ref = ", ".join(f"{LABEL[c['name']]} = {M['airline_names'].get(c['reference'], c['reference']) if c['name'] == 'airline_code' else c['reference']}"
                    for c in M["categorical"])
    st.caption(f"Typical flight (reference): {ref}, and average values for the numbers.")
    st.caption(f"Model check on flights it never saw: ROC-AUC {M['test_auc']:.2f} (0.5 = coin flip, 1 = perfect). "
               f"Average late share in the data: {M['base_late_rate']:.0%}. Balanced class weights make the raw score "
               "run high, so read it as a risk score.")

with st.expander("How does the model work?"):
    st.markdown("""
Logistic regression adds up the inputs, each multiplied by a learned weight, and turns the total into a
number between 0 and 1 with the sigmoid curve: **p = 1 / (1 + e^-(b0 + b1·x1 + b2·x2 + ...))**.

* Numbers (delay, wind, rates...) are first scaled to mean 0 and standard deviation 1, using the training data.
* Categories (airline, airport, time of day, day, turnaround band) are one-hot encoded; the most common category
  in each group is the reference and has weight 0.
* The incoming plane's delay is only known shortly before departure, so this model is for predictions made at the gate.

Full details: `notebooks/02_model.ipynb` and the walkthrough in `docs/`.
""")
