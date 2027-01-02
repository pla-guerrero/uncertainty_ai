# Predictions — Week 5.5

Commit your numbers before opening the lab. All costs are invented; values are negative costs.

*Two-state problem:* leave costs 30 if stressed, treat 10 if healthy, a look 1 (right with probability 0.8), hovering 0.5 (no reading). *Descend problem:* $P(\text{stressed}) = 0.3$ at 40 m; difference of the two states 0.5; noise of one look 1.0, 0.5, 0.25 at 40, 20, 10 m; costs 100 (stressed plot left), 30 (healthy plot treated), 1 (look again), 3 (descend one level and look); at most 12 looks. *Light–dark:* pad at 0, start near 2 with standard deviation 3, good position readings only near 10; missing the pad costs 100, a move 1.

| # | Question | My prediction | Lab result |
|---|---|---|---|
| 1 | Two states: number of alpha-vectors kept after six stages | | |
| 2 | Value at $b = 0.25$ with no, one and three waiting actions allowed | | |
| 3 | Return QMDP obtains at $b = 0.25$ with one and with four waiting actions allowed | | |
| 4 | Descend: optimal value at $b = 0.3$, against deciding at once | | |
| 5 | Descend: return of QMDP | | |
| 6 | Highest price of a descent at which descending is still the best first action | | |
| 7 | Tree search with one state per observation node and 20 000 simulations: its value for "look again at 40 m" (exact: $-8.7$) | | |
| 8 | Tree search with 1000 simulations: loss against the optimum | | |
| 9 | Light–dark: landings missed out of 100 by QMDP, by a search with 400 simulations, by a search with 30 | | |
| 10 | An unmodelled error of 0.2 shared by all looks of a flight: mean return, where the planner states $-7.8$; ratio of the intervals with flights and with plots as units | | |
