# 8. The app

Two versions run the same model:
* **Streamlit app**: [`app/streamlit_app.py`](../app/streamlit_app.py), for Streamlit Community Cloud.
* **Stand-alone web page**: [`web/flight_delay_app.html`](../web/flight_delay_app.html), open it in any browser.

## What you enter

Airline, departure airport, destination (the 10 busiest destinations or "another airport"), a date between
**1 December 2026 and 31 January 2027**, departure time, whether it is the plane's first flight of the day, how late
the incoming plane is, the planned turnaround, the airport's and airline's late rate over the last 7 days, the weather
(temperature, wind, visibility, rain/snow), and optionally busyness and distance.

The app derives the rest: day of the week, part of the day, turnaround band, holiday (25 Dec 2026, 1 Jan 2027,
18 Jan 2027) and freezing.

## What you get

* **Risk score** (0 to 100) and a verdict: *Likely on time*, *Some risk*, or *Likely late* (from the tuned cut-off, 58).
* The **real late share** of test flights with a similar score (calibration table, page 6).
* **What moved the score**: each input's contribution compared with a typical flight.

## How it computes the prediction

The notebook saves the trained model as plain numbers in [`model/model_for_app.json`](../model/model_for_app.json):
the scaler's means and standard deviations, the coefficients, the categories and the cut-off. The app repeats the
logistic regression by hand, so it needs only `streamlit`, `pandas` and `numpy`:

```python
def predict(x):
    z = M["intercept"]
    for n in M["numeric"]:                       # scale, then multiply by the coefficient
        v = min(max(x[n["name"]], n["cap"][0]), n["cap"][1]) if n.get("cap") else x[n["name"]]
        z += (v - n["mean"]) / n["sd"] * n["coef"]
    for b in M["binary"]:                        # 0/1 inputs
        z += x.get(b["name"], 0) * b["coef"]
    for c in M["categorical"]:                   # one-hot: reference category adds 0
        z += c["levels"].get(str(x[c["name"]]), 0.0)
    return 1 / (1 + math.exp(-z))                # sigmoid
```

The notebook checks this hand-made formula against scikit-learn on 200 test flights (largest difference about 1e-16).

## Run and deploy

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Streamlit Community Cloud: https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub** →
repository `sathishbabucse/flight-delay-prediction`, branch `main`, main file `app/streamlit_app.py` → **Deploy**.

Next: [9. Code guide](09_code.md)
