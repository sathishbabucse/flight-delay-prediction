# 5. The logistic regression

## How it works

Logistic regression adds the inputs up, each multiplied by a learned weight (coefficient), and squeezes the total
into a probability between 0 and 1 with the S-shaped **sigmoid**:

```
z = b0 + b1·x1 + b2·x2 + ... + bk·xk
probability of late = 1 / (1 + e^(-z))
```

Training finds the weights that make the predicted probabilities match the real outcomes as closely as possible
(maximum likelihood).

```python
logreg = Pipeline([("prep", prep),
                   ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
logreg.fit(X_train, y_train)
```

`class_weight="balanced"` makes a missed late flight count as much as a false alarm. Without it the model leans
towards always saying "on time", because only 25% of flights are late.

Two versions are trained:
* **Gate model** (main): all features, including how late the incoming plane is.
* **Booking model**: the same without `inbound_arr_delay_min`, for a prediction made when the ticket is bought.

## Reading the model: odds ratios

* **Odds** = chance of late ÷ chance of on time. 25% late means odds of 25:75 = 0.33.
* **Odds ratio (OR)** = e^coefficient. OR 1 = no effect, 1.5 = 50% higher odds of late, 0.7 = 30% lower.
* For a category, the OR compares with the reference category. For a number, the scaled coefficient is turned back
  into a real-world step: `OR = exp(coef / sd × step)`.

![Odds ratios](../charts/21_odds_ratios.png)

| Factor | Odds ratio | In words |
|---|---:|---|
| Turnaround up to 45 min (vs 61-90 min) | 2.29 | more than double the odds |
| Evening 17:00-20:59 (vs morning) | 1.94 | almost double |
| Afternoon 12:00-16:59 (vs morning) | 1.75 | |
| 0.1 inch rain/snow in the past hour | 1.49 | |
| Every 10 knots of wind | 1.44 | |
| Every 10 minutes the incoming plane is late | 1.33 | +33% odds per 10 minutes |
| Freezing (32°F or below) | 1.27 | |
| Holiday | 1.24 | |
| Airline 7-day late rate +10 points | 1.12 | |
| Every 1 mile more visibility | 0.89 | clearer air, fewer delays |
| Every 10°F warmer | 0.88 | |
| Night 00:00-05:59 (vs morning) | 0.71 | |
| Destination MIA / LAX (vs Other) | 1.48 / 0.77 | |
| Departure MCO / LGA (vs ATL) | 1.70 / 0.78 | after weather and the other factors |
| Airline Hawaiian / Republic (vs American) | 1.88 / 0.63 | |
| Plane due after departure (vs 61-90 min) | about 80 | almost all late (aircraft swaps) |

How to say it in a presentation: *"Holding everything else the same, each extra 10 minutes the incoming plane is late
raises the odds of our flight arriving late by about 33%."* Odds ratios show association, not proof of cause.

The full table is printed in the notebook and saved in [`model/results.json`](../model/results.json).

Next: [6. Evaluation](06_evaluation.md)
