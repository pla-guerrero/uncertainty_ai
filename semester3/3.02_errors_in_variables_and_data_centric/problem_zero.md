# Problem zero — Week 3.2

Thirty minutes, before you read the notes.

A colleague wants to replace the FLD formula by a learned model. The training set is single pixels: the two band radiances, each with 0.5 % noise, and a reference value of $F$ for each pixel that you may take as exact. Expressed in $F$, the noise of one pixel is 0.73; across the training scenes $F$ varies with a standard deviation of 0.87.

1. A straight-line fit of $F$ on the two radiances returns coefficients about 40 % smaller than the FLD's $(1.667, -0.667)$, and a lower error on held-out pixels than the FLD. Is the fit wrong? Say what it has learned, in one sentence.
2. The fit is then applied to means of $10 \times 10$ pixels. Does it still beat the FLD? Argue without calculation, then guess the number of pixels at which the two are equal.
3. From Semester 1 you have the covariance matrix of the two radiances of a pixel: 2 % common calibration, 0.15 % band-specific calibration. A network maps the radiances to $F$. Write down how you would obtain the uncertainty of its output with one backward pass. What happens to the number if you keep only the diagonal of the matrix? And for the mean over a field, if you treat the pixels as independent?
4. Over a white reference panel, far brighter than anything in the training set, the network's propagated uncertainty is smaller than over vegetation, and a Monte Carlo check through the network confirms it to 1 %. Do you report it?
5. About 15 % of the class labels in a training set are wrong, and nobody knows which. Propose a way to find candidates from the labels and a classifier alone. What limits how well any such method can work?

Write your attempt at the top of `attempt.md`. Then read the notes.
