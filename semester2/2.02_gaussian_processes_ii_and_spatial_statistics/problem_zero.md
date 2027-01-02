# Problem zero — Week 2.2

Thirty minutes, before you read the notes.

A mosaic gives $F$ for every pixel with a standard uncertainty of 0.34 per pixel ($F \approx 1.5$). The error of a pixel has three parts: noise that differs from pixel to pixel (0.30), a smooth pattern left by an imperfect flat field and band-depth map, alike for pixels within about six pixels of each other (0.15), and a calibration error of 2 % of $F$ that is the same for every pixel of the flight (0.03).

1. You average the 400 pixels of a $20 \times 20$ plot. A colleague states the uncertainty of the mean as $0.34/\sqrt{400} = 0.017$. Under what condition would that be right? Estimate the correct figure, to within a factor of two.
2. What is the smallest uncertainty the mean of any plot can have, however many pixels it contains? Does the answer change for the difference between two plots of the same mosaic?
3. You have this one mosaic and no ground truth. Which of the three parts of the error could you, in principle, learn about from the mosaic itself, and which not? Propose a statistic of the map that would reveal the smooth pattern.
4. The first 8 of the 20 columns of a plot are in the shadow of the neighbouring row and unusable. Is the mean of the remaining 240 pixels a good estimate of the plot mean? Is $s/\sqrt{240}$, with $s$ their sample standard deviation, its uncertainty?
5. A model that predicts $F$ per pixel is validated by leaving out one pixel at a time and predicting it from the others. It scores well. Give two different reasons why its map could still be poor.

Write your attempt at the top of `attempt.md`. Then read the notes.
