# Problem zero — Week 5.8

Thirty minutes, before you read the notes.

An expert pilot flies a drone along a vineyard row. You record him, train a network to reproduce his commands, and validate it on held-out recordings: in 999 of 1000 recorded states it gives his command. Then it flies alone, 100 decisions per row.

1. The network is wrong in one state out of a thousand. Estimate the expected number of decisions per row that are spent off the line. State what you assumed about what happens after a wrong command.
2. Doubling the row length doubles the number of decisions. Does your answer double?
3. At a tree, half of the recordings pass left and half pass right. The network is trained with a squared loss. What does it command in front of the tree?
4. You add an alarm that raises a flag when the input looks unusual, and tune it so that 10 % of good flights are flagged. What does that tell you about the share of crashes that are flagged?
5. You train in a simulator whose wind drag you adjusted to a few slow flights. The simulated and the real slow flights now agree. Is the simulator ready for fast flights?

Write your attempt at the top of `attempt.md`. Then read the notes.
