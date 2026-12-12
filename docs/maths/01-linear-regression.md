# Linear regression: the maths, in my own words

> Template. Replace every prompt in *italics* with your own writing. Short and
> honest beats long and copied. A jury will read this file.

## 1. The model
*What does y_hat = Xw + b mean? What are the shapes of X, w and y? Draw one picture
of a line through points (save it to `assets/` and link it here).*

## 2. The loss
*Why the squared error and not the absolute error? Write the MSE formula.*

## 3. Solution 1: the normal equation
*Write the formula. What is the matrix X^T X, and when can it not be inverted?
Why does the code use `np.linalg.solve` instead of `np.linalg.inv`?*

## 4. Solution 2: gradient descent
*Derive dL/dw and dL/db on paper, step by step. Photograph it or type it here.
What happens if the learning rate is too big? Too small? Show a loss-curve plot
for three learning rates.*

## 5. How I checked it
*Your results against sklearn, and what gradient checking proved.*

## 6. What surprised me
*One or two sentences. This is the part interviewers remember.*
