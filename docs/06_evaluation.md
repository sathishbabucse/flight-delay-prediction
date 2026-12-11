# 6. Evaluation (on 35,229 flights the model never saw)

## The measures

| Measure | Question it answers |
|---|---|
| Accuracy | What share of all predictions were right? |
| Precision | Of the flights we flagged as late, how many really were? (Can you trust an alarm?) |
| Recall | Of the flights that really were late, how many did we catch? |
| F1 | One number balancing precision and recall |
| ROC-AUC | How well does the model rank flights from risky to safe? 0.5 = coin flip, 1.0 = perfect |

## Results

| Model | Cut-off | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always "on time" (baseline) | | 75.0% | 0.0% | 0.0% | 0.0% | 0.500 |
| Logistic regression, gate model | 0.50 | 76.6% | 52.5% | 65.6% | 58.3% | 0.795 |
| **Logistic regression, gate model** | **0.58** | **80.5%** | **62.3%** | **55.5%** | **58.7%** | **0.795** |
| Logistic regression, booking model | 0.50 | 68.3% | 41.0% | 61.1% | 49.0% | 0.713 |

The baseline is 75% accurate but catches **no** late flights, which is why accuracy alone misleads with an imbalanced
target. The booking model is clearly weaker: much of the predictive power comes from what happens on the day.

## Choosing the cut-off

The model outputs a probability; a flight is called "late" above a cut-off. Lower cut-off = more late flights caught
(recall up) but more false alarms (precision down). The cut-off with the best F1 is chosen on a **validation slice of
the training data**, never the test set:

```python
Xa, Xv, ya, yv = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
f1s = [f1_score(yv, (pv >= t).astype(int)) for t in np.arange(0.2, 0.86, 0.01)]
BEST_T = grid[np.argmax(f1s)]   # 0.58
```

![Confusion matrix](../charts/22_confusion_matrix.png)

Of 8,806 late flights the model caught 4,886 (55%); of 7,843 flights it flagged, 4,886 really were late (62%).

![ROC curve](../charts/23_roc_curve.png)

## Calibration: what does a score mean?

Balanced class weights push the probabilities up (the model trains as if late flights were as common as on-time
ones), so the output is best read as a **risk score**. The real late share per score band on the test set:

| Score band | 0-10 | 10-20 | 20-30 | 30-40 | 40-50 | 50-60 | 60-70 | 70-80 | 80-90 | 90-100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Actually late | 8% | 7% | 10% | 13% | 19% | 29% | 42% | 61% | 79% | 87% |

The app shows this real late share next to the score.

Next: [7. Comparison with other models](07_comparison.md)
