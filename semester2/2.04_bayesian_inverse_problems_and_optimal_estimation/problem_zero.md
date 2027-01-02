# Problem zero — Week 2.4

Thirty minutes, before you read the notes.

A two-band camera sees $L_\text{in} = 62.6$ and $L_\text{out} = 154.3$ under $E_\text{in} = 480$, $E_\text{out} = 1200$. The noise of one pixel in one frame is 0.32 and 0.51.

1. Write the two measurement equations as $\mathbf y = K\mathbf x$ with $\mathbf x = (r, F)$ and invert the $2 \times 2$ matrix by hand. Which entries of $K^{-1}$ have you met before, and under what name?
2. A colleague adds a third unknown, the slope of the reflectance between the bands, "to be more realistic", and fits three unknowns to the two radiances with a regularisation term. The software returns three values with error bars. How many quantities were measured? Where did the third come from?
3. A prior says $F = 1 \pm 1$; one frame says $F = 1.9 \pm 0.64$. What do you report? In a thousand pixels that all have $F = 1.5$, would such reports scatter around 1.5?
4. Retrieval software delivers a covariance with every pixel. You average $F$ over a plot of 1000 pixels and divide the standard deviation by $\sqrt{1000}$. Name one kind of error for which that is right and one for which it is wrong. Is the second kind contained in the delivered covariance?
5. You smooth the map of $F$ with a prior that says neighbouring pixels are alike, and it looks far less noisy. What was paid for that, and how would you state the spatial resolution of the smoothed map to a user?

Write your attempt at the top of `attempt.md`. Then read the notes.
