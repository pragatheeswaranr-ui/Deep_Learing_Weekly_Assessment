Task 1 - Neural Network Fundamentals
Objective

To understand neural network basics and implement a 2-4-1 neural network using NumPy to solve the XOR problem.

Technologies Used
Python
NumPy
Matplotlib
PyTorch
Concepts Covered
ReLU, Sigmoid and Softmax
MSE and Binary Cross Entropy
Forward Propagation and Backpropagation
Gradient Descent
PyTorch Autograd
Dropout, BatchNorm and Early Stopping
Model Configuration
Parameter	Value
Input neurons	2
Hidden neurons	4
Output neurons	1
Epochs	5000
Learning rate	0.5
Execution

Install libraries:

bash
pip install numpy matplotlib torch


Run:

bash
py neural_network.py

Output

XOR Predictions:

text
[0.001 1.0 1.0 0.001]


Autograd gradients:

text
w.grad = -32.0
b.grad = -16.0


Loss graph is saved automatically in the output folder.

Conclusion

Successfully implemented and trained a neural network to solve the XOR problem. Learned basic neural network concepts and verified gradients using PyTorch.