# Problem zero — Week 3.8

Thirty minutes, before you read the notes.

1. You fit fluorescence along a transect with planted rows. Your model is too smooth to follow the rows, and it has a variance output. Five copies of it, trained from different initialisations, agree closely. Which of the two reported numbers, "aleatoric" or "epistemic", contains the error at the rows? Would a smaller model report more or less epistemic uncertainty?
2. For each pixel you have one label. Two analysts propose different distributions over the class probability at that pixel, with the same mean. Can any amount of such data (one label at each new pixel) tell which of the two is right?
3. A document says "the band-specific calibration error is within ±0.26 %" and nothing else. You write a rectangular distribution into the budget, for each of two bands, independently. Which statement about the *difference* of the two errors have you just made that the document did not?
4. Two experts diagnose a canopy. The first: drought 99 %, disease 1 %. The second: nutrient deficiency 99 %, disease 1 %. Combine them. Do you believe your result?
5. Twenty networks give probabilities for "stressed" between 0.55 and 0.80. Someone reports the interval [0.55, 0.80] as a statement of ignorance. What happens to the interval with a hundred networks, and what would it take to check the statement?

Write your attempt at the top of `attempt.md`. Then read the notes.
