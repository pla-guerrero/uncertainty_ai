# Problem zero — Week 4.12

Thirty minutes, before you read the notes.

A large encoder was pretrained by others on millions of unlabelled satellite tiles. You keep it fixed, compute 32 numbers per tile, and fit a linear last layer on 400 labelled tiles from one region. Then you apply it to other regions.

1. You want an uncertainty for the last layer. Which model of an earlier week is this, and which of its formulas are exact here, with no approximation?
2. A new tile comes from a region with much brighter soil. Would the uncertainty of question 1 rise? By how much would you expect it to rise if you had 400 000 labelled tiles from the first region instead of 400?
3. Two tiles differ in something you care about, and the encoder returns the same 32 numbers for both. What can the last layer, its uncertainty, a distance in embedding space, or a conformal interval say about the difference?
4. An encoder was trained to reconstruct masked parts of its images. A typical variation of the fluorescence between tiles changes the in-band radiance by about one per cent. Would you expect the 32 numbers to contain it? What would you do to find out?
5. You calibrate 90 % intervals on 400 tiles of the first region. Your colleague calibrates on 4000 tiles of it. Whose intervals are better in the second region?

Write your attempt at the top of `attempt.md`. Then read the notes.
