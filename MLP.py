
# Setup

import numpy as np
import random
rng = np.random.default_rng(27)
x = rng.random((32, 64))
y = rng.integers(0, 10, size=32)
filas = np.arange(len(y))


# Parameters and hyperparameters

w1 = rng.random((64, 64)) * 0.01
b1 = np.zeros((1, 64))
w2 = rng.random((64, 10)) * 0.01
b2 = np.zeros ((1, 10))
alpha = 0.01
epochs = 1500


# Training loop

for epoch in range(epochs):
    
    # Forward

    z1 = (x @ w1 + b1)
    a1 = np.maximum(0, z1)
    z2 = (a1 @ w2 + b2)
    z2_shift = z2 - np.max(z2, axis=1, keepdims=True)
    exp_z2 = np.exp(z2_shift)
    probs = exp_z2 / np.sum(exp_z2, axis=1, keepdims=True)


    # Loss and one-hot

    target_probs = probs[filas, y]
    nll = -np.log(target_probs + 1e-12)
    loss = np.mean(nll)
    one_hot = np.zeros_like(probs)
    one_hot[filas, y] = 1


    # Accuracy

    y_probs = np.argmax(probs, axis=1)
    mask = (y == y_probs)
    successes = mask.sum()
    accuracy_pct = successes / 32 * 100


    # Backward

    dz2 = (probs - one_hot) / len(y)
    dw2 = a1.T @ dz2
    db2 = np.sum(dz2, axis=0, keepdims=True)
    da1 = dz2 @ w2.T
    dz1 = da1 * (z1 > 0)
    dw1 = x.T @ dz1
    db1 = np.sum(dz1, axis=0, keepdims=True)


    # Update

    w2 = w2 - alpha * dw2
    b2 = b2 - alpha * db2
    w1 = w1 - alpha * dw1
    b1 = b1 - alpha * db1
    print(f"epoch {epoch + 1:4d}/{epochs} | loss: {loss:.4f} | accuracy: {accuracy_pct:.2f}%")
    
    






