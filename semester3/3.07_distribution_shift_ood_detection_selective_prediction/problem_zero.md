# Problem zero — Week 3.7

Thirty minutes, before you read the notes.

A network predicts the fluorescence of a plot from a vegetation index and the illumination. It was trained in one region, where its stated uncertainty is right. It is now flown over a second region, without any reference measurement there.

1. In the second region drought has lowered the fluorescence yield by 30 %; canopies and light look exactly as before. What would an algorithm have to compute from the images to notice? Argue that it exists, or that it does not.
2. In a third region only the camera housing is warmer. The housing temperature is an input of the network and has no influence on fluorescence. An alarm "unusual input" goes off. Is the map wrong?
3. You may leave pixels empty. An empty pixel costs you as much as a squared error of 0.03. Write down the rule for which pixels to leave empty. What do you need to know about a pixel, and from whom do you have it?
4. Two networks give the same predictions but different uncertainty maps. With the uncertainties of the first you keep the best 80 % and obtain a smaller error than with those of the second. Does it follow that the uncertainties of the first have the right size?
5. During the flight a program compares the last 100 inputs with the validation data by a test at the 5 % level, and does so ten times. Estimate how often it raises an alarm when nothing has changed. How would you repair it?

Write your attempt at the top of `attempt.md`. Then read the notes.
