# Problem zero — Week 3.13

Thirty minutes, before you read the notes.

A radiative-transfer code takes an hour per run. You want an emulator of the band depth over sun angle, filter centre and filter width, and can afford 72 runs.

1. Twelve runs are done. A model fitted to them gives, for every possible next run, a predicted value, its own uncertainty $\sqrt v$ and the noise $\sigma$ of the run. Two candidates: $\sqrt v = 0.010$ with $\sigma = 0.002$, and $\sqrt v = 0.030$ with $\sigma = 0.025$. Which run teaches you more? Write down the criterion you used, and a second criterion that gives the other answer.
2. A classifier predicts 50 % for two pixels. For the first, every member of an ensemble says 50 %. For the second, half the members say 95 % and half say 5 %. Which pixel should be labelled, and what quantity distinguishes them?
3. You let the model choose the remaining sixty runs where it was most uncertain. A colleague asks for the emulator's error, and you quote the residuals of those sixty runs. Is the number too large, too small, or right?
4. The in-band image of your camera pair alone tells you almost nothing about $F$. So does the continuum image alone. What does a planner conclude that adds one instrument at a time, each time the most informative one?
5. In a flight of 21 minutes, each look at the reference panel costs one minute of flight lines. How many looks would you take, and when? What do you need to know to answer?

Write your attempt at the top of `attempt.md`. Then read the notes.
