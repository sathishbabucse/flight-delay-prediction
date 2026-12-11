# 3. Exploring the data

Before modelling, we ask one question for each factor: *does the share of late flights change when this factor changes?*
In most charts the dashed grey line is the average for all flights (25%).
Code: [`notebooks/01_explore_data.ipynb`](../notebooks/01_explore_data.ipynb).

## The target

![Target balance](../charts/01_target_balance.png)

75% on time, 25% late: an **imbalanced** target. A lazy model that always says "on time" is already 75% accurate,
so accuracy alone will not be enough to judge the model.

![Arrival delay distribution](../charts/02_arrival_delay_distribution.png)

The typical flight arrives about 4 minutes early (schedules are padded), but there is a long tail: 10% are 53+ minutes
late and 1% over 3.5 hours late. That is why we predict *late yes/no* rather than the exact minutes.

## Airline and airport

![Late by airline](../charts/04_late_by_airline.png)

From about 18% (Republic, Allegiant, Delta) to 30% (American) and 34% (Hawaiian, a small group). Airline is useful.

![Late by departure airport](../charts/05_late_by_origin.png)

Chicago O'Hare (32%) and Dallas (30%) worst, Los Angeles (19%) best: January weather matters.

## Time

![Late by day](../charts/06_late_by_day.png)

Most days are 10% to 30% late, but 9 January and 12 to 16 January reach about 50%: the winter storms and cold snap of that week.

![Late by hour](../charts/07_late_by_hour.png)

One of the clearest patterns: 12% late at 6 am, about 30% by 6 pm, falling again at night. The effect goes up then
down, so we use **part of the day as a category** rather than the raw hour (logistic regression draws straight lines).

![Late by weekday](../charts/08_late_by_weekday.png)

Wednesday and Thursday were calmest, but January has only 4 or 5 of each weekday, so this is partly which days had storms.

## The incoming plane and turnaround

![Late by inbound delay](../charts/09_late_by_inbound_delay.png)

The strongest pattern: 17% late when the incoming plane was on time, about 80% when it was over an hour late.

![Late by turnaround](../charts/10_late_by_turnaround.png)

Tight turnarounds (45 min or less) 32% late; 1 to 3 hours about 20%. Again up then down, so we use **bands**.

## Busyness, recent performance, distance

![Busyness and recent rate](../charts/11_busyness_and_recent_rate.png)

Busy hours slightly worse (20% to 26%); a bad previous week at the airport much worse (19% to 37%).

![Late by distance](../charts/12_late_by_distance.png)

Distance barely matters (22% to 27%).

## Weather

![Weather](../charts/12b_weather.png)

All four measures matter: wind over 20 knots about 49% late (22% in calm air), visibility under 3 miles over 40%,
any rain or snow 39% to 49% (22% when dry), freezing 34% (23% otherwise).

## Outliers and correlation

![Outliers](../charts/13_outliers_inbound_delay.png)

Some incoming delays reach many hours. They are real events, not errors, so we keep them but **cap** them at 300 minutes in Step 4.

![Correlation with target](../charts/14_correlation_with_target.png)

Incoming delay stands far ahead. Correlation only measures straight-line links, so up-then-down factors like hour
can look weak here and still be useful. `days_to_holiday` looks strong only because the worst storm days fell around
MLK Day (15 January): correlation is not causation. Some columns repeat each other (distance and scheduled
duration, r = 0.97): **multicollinearity**, handled in Step 4.

Next: [4. Preparing the data](04_preparation.md)
