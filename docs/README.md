# Documentation: predicting late flights step by step

This folder explains the whole project: what was done at each step, why, the charts, and the code behind each step.
Read the pages in order; each one is short and ends with a link to the next.

| # | Page | What it covers |
|---|---|---|
| 1 | [The question and the data](01_data.md) | Target, data source, filters, leakage |
| 2 | [Calculated features and weather](02_features.md) | Busyness, incoming plane, recent late rates, calendar flags, weather join |
| 3 | [Exploring the data](03_exploration.md) | 14 charts with what each one shows |
| 4 | [Preparing the data](04_preparation.md) | Feature choice, bands, train/test split, filling blanks, one-hot, scaling |
| 5 | [The logistic regression](05_model.md) | How it works, training, odds ratios |
| 6 | [Evaluation](06_evaluation.md) | Accuracy, precision, recall, ROC-AUC, threshold, confusion matrix, calibration |
| 7 | [Comparison with other models](07_comparison.md) | Decision tree and gradient boosting |
| 8 | [The app](08_app.md) | How the Streamlit app turns the model into a prediction |
| 9 | [Code guide](09_code.md) | Every script and notebook, what it does and how to run it |

A Word version of the same walkthrough: [Flight_Delay_Logistic_Regression_Walkthrough.docx](Flight_Delay_Logistic_Regression_Walkthrough.docx).

## The procedure at a glance

```mermaid
flowchart LR
    A[BTS on-time data<br/>Jan 2024, 547,271 flights] --> B[Filter: 10 busiest<br/>departure airports]
    W[NOAA airport weather<br/>hourly METAR] --> C
    B --> C[Step 1-2: features<br/>busyness, incoming plane,<br/>7-day late rates, calendar,<br/>weather]
    C --> D[Step 3: explore<br/>charts of % late]
    D --> E[Step 4: prepare<br/>split, fill, cap,<br/>one-hot, scale]
    E --> F[Step 5: logistic<br/>regression]
    F --> G[Step 6: evaluate<br/>on unseen 20%]
    G --> H[Step 7: compare<br/>tree, boosting]
    F --> I[Step 8: app<br/>Streamlit]
```

## Key numbers

| | |
|---|---|
| Flights used | 176,142 (January 2024, departing ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, MCO, LGA) |
| Late share (15+ min) | 25.0% |
| Training / test flights | 140,913 / 35,229 |
| Logistic regression ROC-AUC (test) | 0.795 |
| Accuracy / precision / recall at cut-off 0.58 | 80.5% / 62.3% / 55.5% |
| Gradient boosting ROC-AUC (for comparison) | 0.848 |
