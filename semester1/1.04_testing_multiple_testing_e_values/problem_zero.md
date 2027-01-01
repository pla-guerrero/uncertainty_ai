# Problem zero — Week 1.4

Thirty minutes, before you read the notes.

**Part 1.** An orthomosaic has 5120 pixels. For each pixel you test whether its fluorescence is elevated above a background value, at the 5 % level. No pixel is actually elevated.

(a) How many pixels do you expect to flag?
(b) Propose a rule that makes "at least one false flag" unlikely. What does it cost?
(c) Propose a different goal that tolerates some false flags but keeps them a small fraction of all flags. Can you think of a rule that achieves it?

**Part 2.** During a flight, reference measurements arrive one at a time. After each one you recompute the 95 % Clopper–Pearson interval for the coverage of your uncertainty intervals, and you raise an alarm the first time it excludes 0.95. The method is in fact perfectly calibrated.

(d) Over 2000 reference measurements, is the probability of a false alarm 5 %? More? Less? Give a number you would bet on.
(e) What property would a monitoring statistic need so that you could look after every measurement and still have a 5 % false-alarm guarantee?

Write your attempt at the top of `attempt.md`. Then read the notes.
