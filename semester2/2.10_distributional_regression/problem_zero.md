# Problem zero — Week 2.10

Thirty minutes, before you read the notes.

A flight over one field gives a table with one row per ground cell: the two radiances, an estimate of the sunlit fraction, the field angle, and the number of frames averaged. For a training subset the true fluorescence $F$ of the cell is known. You want, for every cell, an interval that contains its $F$ with probability 90 %, narrower where the cell is well measured and wider where it is not.

1. You are not allowed to assume a distribution for $F$ given the predictors. Propose a loss $L(q, y)$ of a reported number $q$ and the outcome $y$ whose average over many outcomes is smallest when 5 % of the outcomes lie below $q$. Start from the loss whose minimiser is the median.
2. You fit the "5 % line" and the "95 % line" with your loss and find that 90 % of the training cells lie between them. How much have you learned about the quality of the intervals?
3. A network with two outputs, a mean and a standard deviation, is trained on the Gaussian likelihood. In one part of the field its mean is wrong by a fixed amount that it cannot represent. What happens to its standard deviation there? Will the coverage of its 90 % intervals show the problem?
4. You hold out a random quarter of the cells and find 89 % coverage. A colleague holds out one contiguous quarter of the field and finds 67 % with the same method. Neither of you made a mistake. What property of the field explains the difference, and which number would you put in a paper that says the method "works on barley"?
5. The test set has 4096 cells. Roughly how many independent test cases is that, and what would you need to know to answer?

Write your attempt at the top of `attempt.md`. Then read the notes.
