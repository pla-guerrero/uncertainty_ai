# Problem zero — Week 1.9

Thirty minutes, before you read the notes.

A camera is calibrated at four radiance levels, 60, 90, 120 and 150. Its signal is $S = \alpha + \beta L + \varepsilon$ with noise of 30 DN per level. Before the calibration you believe the gain $\beta$ is $300 \pm 30$ DN per unit (from the design) and the offset $\alpha$ is $0 \pm 50$ DN.

1. The fit returns an offset and a gain, each with an uncertainty. Are the two errors related? In which direction, and why?
2. In flight you convert a signal of about 30 000 DN back to radiance. Does the relation of question 1 make the radiance more or less certain than if the two errors were independent?
3. Someone reports "a 95 % interval for the gain". Write down two different things that "95 %" could mean, and a situation in which they give different numbers.
4. The camera's response is in fact slightly curved. You collect a hundred times more calibration data and fit the straight line again. What happens to the interval for the gain, and to the chance that it contains the true small-signal gain?
5. A quadratic always fits at least as well as a line. Propose a principled reason to prefer the line anyway when the data are few.

Write your attempt at the top of `attempt.md`. Then read the notes.
