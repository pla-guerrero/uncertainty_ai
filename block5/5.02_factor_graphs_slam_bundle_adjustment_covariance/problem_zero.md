# Problem zero — Week 5.2

Thirty minutes, before you read the notes.

A small aircraft takes 28 overlapping images of a field from 30 m. Software finds matching points, estimates where every image was taken, and returns a height model. The image coordinates are good to 0.3 pixel.

1. The software has no GNSS and no ground control. Which properties of the result can it know, and which can it not know whatever the quality of the images? Count the unknowable numbers.
2. It now reports "standard deviation of the height of point 17: 28 mm". Is that sentence meaningful in the situation of question 1?
3. You take the estimated camera poses as given and compute the uncertainty of one point from its rays. Is the answer too small, too large or right? Would it be better or worse for the height *difference* of two neighbouring points?
4. The flight used 80 % forward overlap. A colleague says: "60 % is better for heights, because the base between neighbouring images is longer." What is right and what is wrong in this?
5. Every camera position is measured by GNSS, and all positions are 50 mm too high because the base station was entered wrongly. Where in the adjustment report would you see it?

Write your attempt at the top of `attempt.md`. Then read the notes.
