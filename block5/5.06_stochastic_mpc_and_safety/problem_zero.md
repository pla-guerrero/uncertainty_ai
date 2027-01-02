# Problem zero — Week 5.6

Thirty minutes, before you read the notes.

A UAV flies past a mast. Wind pushes it towards the mast with an acceleration that you predict as $-0.64$ m/s², give or take 0.38 m/s².

1. You simulate 64 random control sequences and compute a cost for each. Propose a way to combine them into one plan. What happens to your rule if a constant is added to all costs, and if all costs are multiplied by ten?
2. The vehicle needs an outward acceleration of at least 1.1 m/s² to stay clear. How much should you command so that the requirement fails with probability at most 5 %? Which assumption did you use, and what would you command without it?
3. Write a condition on the *rate of change* of the clearance $h$ that guarantees $h \ge 0$ for all time, still lets the vehicle approach the mast, and can be checked at each instant.
4. You have 300 flights of 70 steps each, with the prediction error at each step. You want a margin that is not exceeded in a whole flight, in 90 % of flights. How many data points do you have?
5. You install that margin in the controller. Is it still a 90 % margin?

Write your attempt at the top of `attempt.md`. Then read the notes.
