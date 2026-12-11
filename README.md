# Flight delay prediction (logistic regression)

Predicting whether a US domestic flight will **arrive 15 or more minutes late**, using official US government
on-time data for January 2024 (flights departing the 10 busiest US airports) plus hourly airport weather.
Includes the data preparation, an exploration notebook, a logistic regression with odds ratios, an evaluation
and model comparison, a Word walkthrough, and a **Streamlit app** that predicts the risk for a flight you set up.

![Odds ratios](charts/21_odds_ratios.png)

**Documentation:** a step-by-step guide with every chart and the code behind each step is in [`docs/`](docs/README.md):
[data](docs/01_data.md) · [features and weather](docs/02_features.md) · [exploration](docs/03_exploration.md) ·
[preparation](docs/04_preparation.md) · [model](docs/05_model.md) · [evaluation](docs/06_evaluation.md) ·
[comparison](docs/07_comparison.md) · [app](docs/08_app.md) · [code guide](docs/09_code.md)

## Results (test set: 35,229 flights the model never saw)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always "on time" (baseline) | 75.0% | 0.0% | 0.0% | 0.0% | 0.500 |
| **Logistic regression** (cut-off 0.58) | **80.5%** | **62.3%** | **55.5%** | **58.7%** | **0.795** |
| Logistic regression, booking-time version (no incoming-plane delay) | 68.3% | 41.0% | 61.1% | 49.0% | 0.713 |
| Decision tree (depth 8) | 80.8% | 62.7% | 57.3% | 59.9% | 0.796 |
| Gradient boosting | 80.9% | 60.5% | 68.5% | 64.2% | 0.848 |

What raises the odds of a late arrival (odds ratios, holding everything else equal):
* each extra 10 minutes the incoming plane is late: **x1.33**
* turnaround of 45 minutes or less (vs 61 to 90 minutes): **x2.29**
* evening departure 17:00 to 20:59 (vs morning): **x1.94**
* every 10 knots of wind: **x1.44**; 0.1 inch of rain or snow in the hour: **x1.49**; freezing temperatures: **x1.27**

## The data

* **Flights:** US Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987-present)*,
  January 2024 (https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_1.zip).
  Filtered to flights departing ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, MCO and LGA, without cancelled and
  diverted flights: **176,142 flights, 25.0% late**.
* **Weather:** hourly METAR reports from each departure airport's weather station (NOAA ASOS), via the Iowa
  Environmental Mesonet archive (https://mesonet.agron.iastate.edu/request/download.phtml). Each flight gets the last report
  at or before its scheduled departure (within 90 minutes).
* **Target:** `is_late` = 1 if the arrival delay is 15 minutes or more (the official US definition).
* **Leakage:** columns only known after the flight (departure delay, delay causes, taxi times) are kept apart in
  `data/flights_2024_01_top10_leakage.csv.gz` and never used for prediction.

| File | What it is |
|---|---|
| `data/flights_2024_01_top10.csv.gz` | The modelling dataset (pandas reads .gz directly) |
| `data/flights_2024_01_top10_leakage.csv.gz` | After-the-flight columns, joined by `flight_id` (do not use as features) |
| `data/flights_2024_01_top10_cancelled_diverted.csv` | Cancelled and diverted flights |
| `data/weather_asos_2024_01.csv` | Hourly weather for the 10 airports (UTC) |

The full column list with plain-English meanings is in the walkthrough (`docs/`) and in `src/make_excel.py`.

## Repository layout

```
app/streamlit_app.py      Streamlit app (uses model/model_for_app.json, no scikit-learn needed)
model/                    model_for_app.json (scaler, coefficients, categories), results.json (metrics)
notebooks/                01_explore_data.ipynb (Step 3), 02_model.ipynb (Steps 4 to 7)
charts/                   all charts as PNG
docs/                     step-by-step documentation (Markdown) and the Word walkthrough
src/                      scripts that rebuild the data, notebooks, model and HTML app
web/flight_delay_app.html stand-alone HTML version of the app (open in a browser)
```

## The app

Pick a flight between **December 2026 and January 2027**: airline, departure airport, destination (the 10 busiest
destinations, or "another airport"), date, departure time, how late the incoming plane is, turnaround time, the recent
late rates and the weather. The app shows the risk score, a verdict and the factors that moved the score.
The model learned from January 2024; December and January are winter months like the training data, but airline
schedules and performance may have changed since. Holidays in the window: 25 Dec 2026, 1 Jan 2027, 18 Jan 2027 (MLK Day).

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository: `sathishbabucse/flight-delay-prediction`, branch: `main`, main file path: `app/streamlit_app.py`.
4. Click **Deploy**. The first build takes a few minutes.

## Re-run the analysis

```bash
pip install -r requirements-dev.txt
python src/make_eda_notebook.py data/flights_2024_01_top10.csv.gz notebooks charts
python src/make_model_notebook.py data/flights_2024_01_top10.csv.gz notebooks charts model
```

To rebuild the dataset from the raw downloads (for example to add more months), put the BTS monthly zips and the
weather CSV in a `raw/` folder and run `python src/build_dataset.py raw work`.

## How the model works (short version)

1. **Features**, all known before departure: airline, departure airport, destination (10 busiest + "Other"), part of the day, day of week, holiday,
   how late the same aircraft's previous flight arrived, planned turnaround (in bands), the airport's and airline's
   late rate over the previous 7 days, busyness, distance, and weather (temperature, wind, visibility, precipitation, freezing).
2. **Preparation:** 80/20 stratified train/test split; blanks filled and extreme values capped using training data only;
   one-hot encoding (most common category as reference); standard scaling.
3. **Model:** `LogisticRegression(class_weight="balanced")`; cut-off tuned for best F1 on a validation split.
4. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrix; compared with a decision tree and gradient boosting.

## Limitations

* One month (January 2024), a winter month with several storms. The app applies it to Dec 2026 to Jan 2027.
* Destination is limited to the 10 busiest destinations; all others share one "Other" group.
* Weather at the departure airport only.
* The incoming-plane delay is only known shortly before departure, so this is a "at the gate" model. The booking-time
  version without it reaches ROC-AUC 0.71.
* Balanced class weights make the raw probabilities run high; the app shows the real late share for each score band.

For learning purposes only, not for travel decisions.
