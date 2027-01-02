# Problem zero — Week 2.6

Thirty minutes, before you read the notes.

You have a program that simulates the two camera signals of one block of pixels for any fluorescence $F$ and reflectance $r$. It draws photon noise and a calibration error internally and returns two numbers. There is no formula for the probability of its output.

1. Propose a procedure that returns draws from the posterior of $F$ given one observed pair of numbers, using only runs of the program. How does its cost change when you demand a closer match between simulated and observed numbers, and how would that change with ten observed numbers instead of two?
2. A colleague hands you a black box that returns "posterior samples" for any observation. Design a test, using only the prior and the program, that could show the box to be wrong. Then apply your test, in thought, to a box that ignores the observation and returns draws from the prior. Does it pass?
3. In the real instrument the in-band filter sits 20 pm from the centre assumed in the program. Will the test of question 2 notice? Will the fit of $(F, r)$ to the two observed numbers leave a residual?
4. You add "the band depth of the program may be wrong by about 0.7 %" to the model as an unknown with a prior. What determines the width of the posterior of $F$ after one block, and after a million blocks?
5. Name one measurement in the field after which data, not a prior, decide between "more fluorescence" and "a different band depth".

Write your attempt at the top of `attempt.md`. Then read the notes.
