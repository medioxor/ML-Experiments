# Reference: https://www.kaggle.com/code/jhoward/how-does-a-neural-net-really-work
import numpy as np
from functools import partial
import tinygrad as tg

np.random.seed(42)

# This is the function we are trying to teach the neural network to learn.
# In a real-world scenario, this would be some unknown function that we are trying to learn
# however to verify that the neural network is learning, we will use this known function.
def f(x): return 3*x**2 + 2*x + 1

# These functions add noise to the training data we are going to use to train the neural network.
# This makes the problem more realistic as training data is often noisy and functions can get quite
# complex.
def noise(x, scale): return tg.Tensor(np.random.normal(scale=scale, size=x.shape))
def add_noise(x, mult, add): return x * (1+noise(x,mult)) + noise(x,add)

# Here we create the training data we are going to use to train the neural network where
# x is the input data and y is the output data which would be the output of the function f(x)
# with noise added. The whole point of this exercise is to teach the neural network to
# understand the relationship between the input and output data so that it can predict the
# output for new input data.

# Create 20 evenly spaced points from -2 to 2 then convert to a 2D tensor with a single column.
x = tg.Tensor.linspace(-2, 2, steps=20)[:,None]
# Create the expected output for each point in x using the function f(x) with noise added.
# In a real-world scenario, this would be your observed outputs (e.g., house prices, temperatures, etc.)
y = add_noise(f(x), 0.15, 1.5)


# We define a function that can be used to create a quadratic function
# with arbitrary coefficients a, b, and c which you can think of as the weights
# of the neural network. Through training, the neural network will learn the optimal coefficients
# that best fit the data, essentially learning the function f(x) without knowing the coefficients ahead of time.
def quad(a, b, c, x): return a*x**2 + b*x + c

# We create a partial function that can be used to create a quadratic function with arbitrary coefficients a, b, and c.
# Create a specific quadratic with a=3, b=2, c=1: f2 = mk_quad(3, 2, 1)
# Now you can call it with just x: result = f2(5)
def mk_quad(a, b, c): return partial(quad, a, b, c)

# We now define a loss function which measures the difference between the predicted output and the expected output.
# It takes the prediction (pred) and the expected output (act) and returns the mean absolute error. The smaller the
# value of the loss, the better the neural network is performing because it means the predicted output is closer to the expected output
# which means the neural network is learning the function f(x) correctly.
def mae(pred: tg.Tensor, act: tg.Tensor) -> tg.Tensor: return (pred - act).abs().mean()

# We now define a function that can be used to create a quadratic function with arbitrary coefficients a, b, and c
# and then call the function we just created with the input data x. We then use the output of this function and the expected output y which is then passed
# to the loss function. The loss function then returns the mean absolute error which is then used to update the weights of the neural network.
def quad_mae(params):
    f = mk_quad(*params)
    return mae(f(x), y)

# We now define the weights of the neural network.
abc = tg.Tensor([1.1, 1.1, 1.1])
# This tells TinyGrad that operations on the abc Tensor should be tracked for gradient descent.
abc.requires_grad_()

# We now define a function that can be used to update the weights of the neural network.
def step():
    global abc
    loss = quad_mae(abc)
    loss.backward()
    abc -= abc.grad*0.01
    return loss

def main():
    # Does a BEAM search on the kernels, searching many possible implementations for what runs the fastest on your hardware.
    with tg.Context(BEAM=2):
        jit_step = tg.TinyJit(step)
        
        for i in range(7000):
            loss = jit_step()
            if i%100 == 0:
                tg.Tensor.training = False
                loss = jit_step()
                print(f"Step {i} Loss: {loss.numpy()}")

if __name__ == "__main__":
    main()
