# Problem zero — Week 3.14

Thirty minutes, before you read the notes.

You have retrieved the fluorescence of five plots: 0.8, 1.1, 1.3, 2.0 and 2.8. You want the mean over the population of plots from which they came.

1. Suppose you could observe every other plot of the population. Would any uncertainty about the mean be left? State in one sentence what the uncertainty of the mean is uncertainty *about*.
2. You invent the missing plots one at a time: each new value is a copy of a value chosen uniformly among all values so far, including the invented ones. After a thousand steps you compute the mean, and you repeat the procedure many times. Do you get the same mean each time? Would you, if each new value were copied from the five originals only?
3. Compare the spread you expect in question 2 with the ordinary bootstrap. Larger, smaller or equal?
4. A network receives a small table of plots and a new plot, and predicts the new value with an uncertainty. It was trained on a million small synthetic tables. For which real tables do you expect its uncertainty to be right?
5. All the synthetic tables had a noise of 10 % of the signal. Your reference has 30 %. You give the network 40 rows, then 4000. What happens to the coverage of its intervals?

Write your attempt at the top of `attempt.md`. Then read the notes.
