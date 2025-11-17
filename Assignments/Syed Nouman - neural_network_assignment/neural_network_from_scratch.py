import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

X, y = make_blobs(n_samples=300, centers=3, n_features=2, random_state=42, cluster_std=2.5,)
enc = OneHotEncoder(sparse_output=False)
Y = enc.fit_transform(y.reshape(-1, 1))  # one-hot encoding
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)


def relu(Z):
    return np.maximum(0, Z)

def relu_derivative(Z):
    return (Z > 0).astype(float)

def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return expZ / np.sum(expZ, axis=1, keepdims=True)

def cross_entropy_loss(Y_pred, Y_true):
    m = Y_true.shape[0]
    return -np.sum(Y_true * np.log(Y_pred + 1e-9)) / m

def accuracy(Y_pred, Y_true):
    return np.mean(np.argmax(Y_pred, axis=1) == np.argmax(Y_true, axis=1))

# ==== 3. Neural Network Training ====
def train_nn(X, Y, hidden_size=4, lr=0.05, epochs=200, batch_size=16, sgd=False):
    np.random.seed(42)
    n_in, n_out = X.shape[1], Y.shape[1]

    # Initialize weights
    W1 = np.random.randn(n_in, hidden_size) * 0.01
    b1 = np.zeros((1, hidden_size))
    W2 = np.random.randn(hidden_size, n_out) * 0.01
    b2 = np.zeros((1, n_out))

    m = X.shape[0]
    losses = []

    for epoch in range(epochs):
        # Shuffle data
        indices = np.arange(m)
        np.random.shuffle(indices)
        X, Y = X[indices], Y[indices]

        # Mini-batch or SGD
        for i in range(0, m, 1 if sgd else batch_size):
            Xb = X[i:i + (1 if sgd else batch_size)]
            Yb = Y[i:i + (1 if sgd else batch_size)]

            # ---- Forward Pass ----
            Z1 = Xb @ W1 + b1
            A1 = relu(Z1)
            Z2 = A1 @ W2 + b2
            A2 = softmax(Z2)

            # ---- Loss ----
            loss = cross_entropy_loss(A2, Yb)

            # ---- Backward Pass ----
            dZ2 = A2 - Yb
            dW2 = A1.T @ dZ2 / Xb.shape[0]
            db2 = np.sum(dZ2, axis=0, keepdims=True) / Xb.shape[0]

            dZ1 = (dZ2 @ W2.T) * relu_derivative(Z1)
            dW1 = Xb.T @ dZ1 / Xb.shape[0]
            db1 = np.sum(dZ1, axis=0, keepdims=True) / Xb.shape[0]

            # ---- Parameter Update ----
            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2

        # Store loss every 20 epochs
        if epoch % 20 == 0:
            preds = softmax(relu(X @ W1 + b1) @ W2 + b2)
            acc = accuracy(preds, Y)
            losses.append(loss)
            print(f"Epoch {epoch:03d} | Loss: {loss:.4f} | Train Acc: {acc:.4f}")

    return W1, b1, W2, b2, losses


hidden_sizes = [2, 4, 6, 8, 10]
results = {}

for h in hidden_sizes:
    print(f"\n=== Training with Hidden Neurons: {h} ===")
    W1, b1, W2, b2, losses = train_nn(
        X_train, Y_train,
        hidden_size=h, lr=0.1, epochs=300, batch_size=16, sgd=True
    )

    preds = softmax(relu(X_test @ W1 + b1) @ W2 + b2)
    acc = accuracy(preds, Y_test)
    results[h] = acc
    print(f"Test Accuracy for hidden={h}: {acc:.4f}\n")

plt.figure(figsize=(8, 5))
plt.plot(hidden_sizes, [results[h] for h in hidden_sizes], marker='o')
plt.title("Accuracy vs Hidden Layer Size")
plt.xlabel("Hidden Neurons")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()
