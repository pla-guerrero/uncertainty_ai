# Problem zero — Week 3.9

Thirty minutes, before you read the notes.

Two cameras, one per band, look at a canopy from 30 m. They sit 10 cm apart. The in-band image is resampled onto the grid of the out-of-band image, and $F = (L_\text{in} - d\,L_\text{out})/(1 - d)$ is computed pixel by pixel. The reflectance of the canopy changes by about 5 % from one pixel to the next.

1. The registration is wrong by a tenth of a pixel. Estimate the error of $F$ in a typical pixel. Is it larger or smaller than $F = 1.5$? Would the sign change if the other band were the displaced one?
2. The registration error is the same for all pixels. Is the error of the mean of $F$ over a large plot therefore as large as in a single pixel?
3. You keep only the sunlit pixels, selected by their brightness in one band. Does the answer to question 2 change?
4. The two images were aligned perfectly for the soil. What happens at the top of a plant one metre high?
5. A network returns a map of $F$ with a standard deviation for every pixel, and the standard deviations are correct. What else do you need to state the uncertainty of the mean over a plot, and could the network's training loss have told you that it was missing?

Write your attempt at the top of `attempt.md`. Then read the notes.
