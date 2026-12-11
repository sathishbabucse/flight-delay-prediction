# 7. Comparison with other models

Same prepared inputs, same test set, cut-off 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression (gate) | 76.6% | 52.5% | 65.6% | 58.3% | 0.795 |
| Decision tree (depth 8) | 80.8% | 62.7% | 57.3% | 59.9% | 0.796 |
| Gradient boosting | 80.9% | 60.5% | 68.5% | 64.2% | 0.848 |

```python
models = {
    "Decision tree (depth 8)": DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced"),
    "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced"),
}
```

![Model comparison](../charts/24_model_comparison.png)

* **Decision tree:** a flowchart of yes/no questions. Similar ranking quality to logistic regression.
* **Gradient boosting:** hundreds of small trees, each fixing the previous ones' mistakes. The most accurate, because it
  finds combinations a straight-line model can't (for example "evening + bad week + tight turnaround" being worse than
  the three effects added up).

**Why logistic regression is still a fair choice:** every coefficient has a plain meaning (odds ratios), it trains in
seconds, rarely overfits, and its formula is simple enough to run inside the app without any machine-learning library.
Present it as the explainable model, with boosting as the accuracy ceiling.

## Limitations

* One month (January 2024), a winter month with several storms. The app applies the model to December 2026 and
  January 2027, which are also winter months, but airline schedules and performance may have changed since 2024.
* Weather at the departure airport only, not the destination or along the route.
* The incoming-plane features use the aircraft that actually flew; swaps during disruptions are only known on the day.
* Straight-line effects only, unless interactions are added by hand.
* A random 80/20 split mixes days; a stricter test trains on earlier weeks and tests on later ones.

Next: [8. The app](08_app.md)
