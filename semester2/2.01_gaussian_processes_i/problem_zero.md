# Problem zero — Week 2.1

Thirty minutes, before you read the notes.

In Week 1.7 you fitted the band-depth map with a polynomial surface and chose its degree with a chi-square. In Week 1.8 a reference panel was read several times during a flight.

1. Suppose that instead of a polynomial degree you state only this: "the depths at two pixels 5 apart are almost the same; at 50 apart they are hardly related". Is that enough to predict the depth at an unmeasured pixel from measured ones, with an uncertainty? Write down what the prediction would have to look like, and what else you would need.
2. A panel is read at $t = 0$ and $t = 20$ min. After removing the trend with sun angle, the band depth deviates by $+0.20\,\%$ and $-0.10\,\%$, each reading good to $0.05\,\%$. Give your estimate of the deviation at $t = 10$ min and at $t = 40$ min, each with an uncertainty. List what you assumed.
3. Your uncertainty at $t = 10$ min: should it depend on the values $+0.20$ and $-0.10$, or only on the times of the readings? Give one argument for each answer.
4. A very wiggly curve passes through all of twelve noisy points; a straight line misses most of them. Without setting data aside, propose a single number, computable from the twelve points, that prefers something in between. What does it reward and what does it penalise?
5. The method you sketched in question 2, applied to a time series of 100 000 readings, seems to need a matrix with $10^{10}$ entries. Do you believe that is unavoidable? What property of the problem could you exploit?

Write your attempt at the top of `attempt.md`. Then read the notes.
