# 9. Code guide

## Files

| File | Step | What it does |
|---|---|---|
| [`src/build_dataset.py`](../src/build_dataset.py) | 1, 2 | Reads the BTS monthly zips (and the weather CSV if present), picks the 10 busiest departure airports, splits off cancelled/diverted flights, builds every feature, joins weather, writes the full CSV, the leakage CSV and the cancelled/diverted CSV |
| [`src/make_excel.py`](../src/make_excel.py) | 1 | Builds the Excel workbook (Read Me, Summary with live formulas, Data Dictionary, Flights, Leakage, Cancelled & Diverted) |
| [`src/make_eda_notebook.py`](../src/make_eda_notebook.py) | 3 | Writes and runs `notebooks/01_explore_data.ipynb`, saving every chart to `charts/` |
| [`src/make_model_notebook.py`](../src/make_model_notebook.py) | 4 to 7 | Writes and runs `notebooks/02_model.ipynb`; saves charts, `model/model_for_app.json` and `model/results.json` |
| [`notebooks/01_explore_data.ipynb`](../notebooks/01_explore_data.ipynb) | 3 | The exploration, with a plain-English note after each chart |
| [`notebooks/02_model.ipynb`](../notebooks/02_model.ipynb) | 4 to 7 | Preparation, logistic regression, odds ratios, evaluation, comparison, export |
| [`app/streamlit_app.py`](../app/streamlit_app.py) | 8 | The Streamlit app |
| [`src/app_template.html`](../src/app_template.html), [`src/make_app.py`](../src/make_app.py) | 8 | The stand-alone web app: `make_app.py` puts the model JSON into the template and writes `web/flight_delay_app.html` |
| [`src/make_walkthrough.js`](../src/make_walkthrough.js) | docs | Builds the Word walkthrough from `model/results.json` and `charts/` (Node.js, `docx` package) |

## Data files

| File | Rows | Notes |
|---|---:|---|
| `data/flights_2024_01_top10.csv.gz` | 176,142 | The modelling dataset; `pd.read_csv` reads `.gz` directly |
| `data/flights_2024_01_top10_leakage.csv.gz` | 176,142 | After-the-flight columns, `LEAK_` prefix, join on `flight_id` |
| `data/flights_2024_01_top10_cancelled_diverted.csv` | 6,347 | Never used for the model |
| `data/weather_asos_2024_01.csv` | 7,434 | Hourly weather, 10 airports, UTC; `M` = missing, `T` = trace |

## Re-running

```bash
pip install -r requirements-dev.txt

# Step 3: exploration notebook + charts
python src/make_eda_notebook.py data/flights_2024_01_top10.csv.gz notebooks charts

# Steps 4-7: model notebook + charts + model files
python src/make_model_notebook.py data/flights_2024_01_top10.csv.gz notebooks charts model

# Stand-alone web app
python src/make_app.py model/model_for_app.json src/app_template.html web/flight_delay_app.html
```

Or open the notebooks in Jupyter and run them top to bottom: they read `../data/flights_2024_01_top10.csv.gz`.

## Rebuilding the dataset from the raw downloads

1. Download the BTS month(s): `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2024_<M>.zip`
2. Download the weather: https://mesonet.agron.iastate.edu/request/download.phtml (stations ATL, DFW, DEN, ORD, CLT,
   PHX, LAX, LAS, MCO, LGA; variables tmpf, sknt, vsby, p01i; time zone UTC; comma-separated; routine reports).
3. Put the files in `raw/` and run:

```bash
python src/build_dataset.py raw work
python src/make_excel.py work          # optional Excel workbook
```

`build_dataset.py` uses whatever months are in `raw/`, so adding more months is just adding more zips.

## Main libraries

pandas and numpy (data), scikit-learn (`train_test_split`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`,
`LogisticRegression`, `DecisionTreeClassifier`, `HistGradientBoostingClassifier`, metrics), matplotlib (charts),
nbformat/nbconvert (building and running notebooks), openpyxl (Excel), streamlit (app).

Back to the [documentation index](README.md).
