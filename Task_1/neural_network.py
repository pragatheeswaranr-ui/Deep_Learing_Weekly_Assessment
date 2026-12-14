
import numpy as np
import matplotlib.pyplot as plt
import torch
import os


# 1. ACTIVATION FUNCTIONS


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)



# 2. LOSS FUNCTIONS


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )



# 3. TEST ACTIVATION AND LOSS FUNCTIONS


print("Softmax:", np.round(
    softmax(np.array([2.0, 1.0, 0.1])), 3
))

print("ReLU:", relu(np.array([-2, 0, 3])))
print("Sigmoid:", sigmoid(np.array([0, 1, -1])))

print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(
    np.array([1, 0]), np.array([0.8, 0.2])
))



# 4. XOR DATASET


X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float64)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float64)



# 5. INITIALIZE 2-4-1 NEURAL NETWORK


np.random.seed(42)

input_size = 2
hidden_size = 4
output_size = 1

# XOR-friendly initialization
W1 = np.array([
    [1.0, -1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0, 1.0]
])

b1 = np.zeros((1, hidden_size))

W2 = np.full((hidden_size, output_size), 2.0)
b2 = np.array([[-2.0]])



# 6. FORWARD PROPAGATION


def forward(X, W1, b1, W2, b2):

    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = sigmoid(z2)

    return z1, a1, z2, a2



# 7. TRAINING USING BACKPROPAGATION


def train_network(learning_rate, epochs=5000):

    W1_train = W1.copy()
    b1_train = b1.copy()
    W2_train = W2.copy()
    b2_train = b2.copy()

    losses = []

    for epoch in range(epochs):

        # Forward pass
        z1, a1, z2, y_pred = forward(
            X, W1_train, b1_train, W2_train, b2_train
        )

        # Calculate loss
        loss = cross_entropy(y, y_pred)
        losses.append(loss)

        # Backward pass
        m = X.shape[0]

        # Sigmoid + Binary Cross Entropy derivative
        dz2 = (y_pred - y) / m

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2_train.T)

        # ReLU derivative
        dz1 = da1 * (z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent updates
        W1_train -= learning_rate * dW1
        b1_train -= learning_rate * db1

        W2_train -= learning_rate * dW2
        b2_train -= learning_rate * db2

        # Stop if numerical divergence occurs
        if not np.isfinite(loss):
            break

    final_predictions = forward(
        X, W1_train, b1_train, W2_train, b2_train
    )[3]

    return losses, final_predictions



# 8. TRAIN WITH REQUIRED LEARNING RATE


losses, predictions = train_network(
    learning_rate=0.5,
    epochs=5000
)

print("\nXOR Predictions:")
print(np.round(predictions.flatten(), 3))

print("\nFinal Loss:")
print(losses[-1])



# 9. COMPARE LEARNING RATES


loss_001, pred_001 = train_network(0.01)
loss_05, pred_05 = train_network(0.5)
loss_5, pred_5 = train_network(5.0)



# 10. PLOT LOSS CURVES

plt.figure(figsize=(10, 6))

plt.plot(loss_001, label="Learning Rate = 0.01")
plt.plot(loss_05, label="Learning Rate = 0.5")
plt.plot(loss_5, label="Learning Rate = 5.0")

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.title("XOR Neural Network - Learning Rate Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()

# Create output folder automatically
os.makedirs("output", exist_ok=True)

# Save graph inside output folder
plt.savefig("output/loss_curve.png", dpi=300, bbox_inches="tight")

print("Loss curve saved successfully in output folder!")

plt.show()
plt.close()

# 11. PYTORCH AUTOGRAD VERIFICATION


w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = torch.tensor(2.0)
t = torch.tensor(10.0)

loss = (w * x + b - t) ** 2

loss.backward()

print("\nPyTorch Autograd:")
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())



# 12. MANUAL GRADIENT VERIFICATION


# L = (wx + b - t)^2
# dL/dw = 2(wx + b - t) * x
# dL/db = 2(wx + b - t)

manual_dw = 2 * (1 * 2 + 0 - 10) * 2
manual_db = 2 * (1 * 2 + 0 - 10)

print("\nManual Gradients:")
print("dL/dw =", manual_dw)
print("dL/db =", manual_db)
