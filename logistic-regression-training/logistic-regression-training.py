
import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000
) -> tuple[np.ndarray, float]:

    N, D = X.shape

    # 1. Initialize weights and bias
    w = np.zeros(D)
    b = 0.0

    # 2. Gradient descent training loop
    for _ in range(steps):

        # Forward propagation
        z = X @ w + b
        p = _sigmoid(z)

        # Calculate gradients
        dw = (X.T @ (p - y)) / N
        db = np.sum(p - y) / N

        # Update parameters
        w -= lr * dw
        b -= lr * db

    return w, float(b)
