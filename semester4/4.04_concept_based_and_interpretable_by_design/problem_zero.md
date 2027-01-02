# Problem zero — Week 4.4

Thirty minutes, before you read the notes.

A network classifies tiles as *row crop* or *meadow*. You want to know whether it uses the concept "dry vegetation", and you have 100 tiles of dry vegetation and a large pool of arbitrary tiles.

1. Inside the network each tile is a vector of 64 activations. Propose a direction in that space that stands for "dry", and a number that says how strongly the output depends on it. Name one alternative to your direction that is just as defensible.
2. You repeat the analysis 50 times, each time with the same 100 dry tiles and a new random set from the pool, and get 50 numbers whose mean differs clearly from "no effect". What could you conclude if the 100 "dry" tiles had themselves been picked at random?
3. A second network is forced to predict five named concepts first (NDVI, shaded, …) and computes its output from those five numbers only. Each concept is predicted well. Can the output still use information that is not in the five concepts? How?
4. An expert replaces one predicted concept by its true value. Give a case in which the output gets worse although nothing was wrong with the expert or the network.
5. The FLD computes fluorescence from two radiances and a band depth. In what sense is it "interpretable", and can something other than fluorescence hide under the name $F$?

Write your attempt at the top of `attempt.md`. Then read the notes.
