# Problem zero — Week 2.13

Thirty minutes, before you read the notes.

1. You check a map of $F$ on 20 reference plots of 400 pixels each and calibrate a 90 % conformal interval on the 8000 absolute errors. The errors inside a plot are strongly correlated. Is the interval valid for a random pixel of the same 20 plots? For a pixel of a new plot? How many exchangeable observations do you have?
2. A mask removes shaded pixels. You want it to miss at most 10 % of them on average. On 20 calibration tiles you choose the least aggressive setting whose average miss rate is below 10 %. Will the average miss rate on new tiles be below 10 %? If not, in which direction is it off, and what would you change?
3. You try 100 settings of an algorithm on the same calibration data and keep one that meets the requirement. What did Week 1.4 say about this, and what changes if the miss rate can only fall as the setting increases?
4. A conformal interval is a yes-or-no statement at one level $\alpha$. How would you turn conformal prediction into a full probability distribution for $F$ of one pixel? What could "calibrated" mean for it?
5. A map predicts $F$ for 1600 plots, and 30 of them have reference values. Propose an estimate of the field mean that uses both. When is it worse than the mean of the 30?

Write your attempt at the top of `attempt.md`. Then read the notes.
