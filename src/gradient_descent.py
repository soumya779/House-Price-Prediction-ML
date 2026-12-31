
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class GradientDescentRegressor:

    def __init__(
        self,
        learning_rate=0.01,
        epochs=300,
        method="batch",
        batch_size=32,
        random_state=42
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.method = method
        self.batch_size = batch_size
        self.random_state = random_state

        self.weights = None
        self.bias = 0
        self.loss_history = []
        self.training_time = 0

        self.x_scaler = StandardScaler()
        self.y_mean = None
        self.y_std = None

    def fit(self, X, y):

        start_time = time.perf_counter()

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        # Scale input features
        X = self.x_scaler.fit_transform(X)

        # Scale target values
        self.y_mean = np.mean(y)
        self.y_std = np.std(y)

        if self.y_std == 0:
            raise ValueError("Target values have zero variance.")

        y_scaled = (y - self.y_mean) / self.y_std

        samples, features = X.shape

        self.weights = np.zeros(features)
        self.bias = 0.0

        rng = np.random.default_rng(self.random_state)

        for epoch in range(self.epochs):

            if self.method == "batch":
                batches = [(X, y_scaled)]

            elif self.method == "sgd":
                indices = rng.permutation(samples)
                batches = [
                    (X[i:i+1], y_scaled[i:i+1])
                    for i in indices
                ]

            elif self.method == "mini_batch":
                indices = rng.permutation(samples)
                batches = [
                    (X[indices[i:i+self.batch_size]],
                     y_scaled[indices[i:i+self.batch_size]])
                    for i in range(0, samples, self.batch_size)
                ]

            else:
                raise ValueError(
                    "Method must be batch, sgd, or mini_batch"
                )

            # Update weights and bias
            for X_batch, y_batch in batches:

                predictions = X_batch @ self.weights + self.bias
                errors = predictions - y_batch

                dw = (2 / len(X_batch)) * (X_batch.T @ errors)
                db = 2 * np.mean(errors)

                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

            # Calculate loss after each epoch
            epoch_predictions = X @ self.weights + self.bias
            loss = np.mean((epoch_predictions - y_scaled) ** 2)

            self.loss_history.append(loss)

        self.training_time = time.perf_counter() - start_time

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)
        X_scaled = self.x_scaler.transform(X)

        predictions_scaled = X_scaled @ self.weights + self.bias

        return predictions_scaled * self.y_std + self.y_mean


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "house_data.csv"

df = pd.read_csv(DATASET_PATH)

df = df.drop(columns=["house_id"])
df = df.drop_duplicates()
df = df.dropna(subset=["house_price_inr"])

for col in ["has_garage", "has_pool"]:
    df[col] = df[col].astype(int)

X = df.drop(columns=["house_price_inr"])
y = df["house_price_inr"]

# --------------------------------------------------
# 2. TRAIN TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------------------------
# 3. TRAIN THREE METHODS
# --------------------------------------------------

methods = ["batch", "sgd", "mini_batch"]

models = {}
results = []

for method in methods:

    print("\nTraining:", method.upper())

    model = GradientDescentRegressor(
        learning_rate=0.01,
        epochs=300,
        method=method,
        batch_size=32,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    models[method] = model

    results.append({
        "Method": method.upper(),
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Training Time (seconds)": model.training_time
    })

    print("MSE:", mse)
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)
    print("Training Time:", model.training_time)


# --------------------------------------------------
# 4. MODEL COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame(results)

print("\n========== GRADIENT DESCENT COMPARISON ==========")
print(comparison.to_string(index=False))

# --------------------------------------------------
# 5. CREATE RESULTS FOLDER
# --------------------------------------------------

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    RESULTS_DIR / "gradient_descent_comparison.csv",
    index=False
)

# --------------------------------------------------
# 6. CONVERGENCE GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for method, model in models.items():
    plt.plot(
        model.loss_history,
        label=method.upper()
    )

plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error (Scaled)")
plt.title("Gradient Descent Convergence Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "gradient_descent_convergence.png"
)

plt.show()

# --------------------------------------------------
# 7. TRAINING TIME GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Method"],
    comparison["Training Time (seconds)"]
)

plt.xlabel("Gradient Descent Method")
plt.ylabel("Training Time (seconds)")
plt.title("Training Time Comparison")
plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "gradient_descent_training_time.png"
)

plt.show()

print("\nGradient Descent experiments completed successfully!")
print("Comparison saved in results folder.")
print("Graphs saved in results/graphs folder.")
