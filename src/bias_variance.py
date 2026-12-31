
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(BASE_DIR / "dataset" / "house_data.csv")

df = df.drop(columns=["house_id"])
df = df.drop_duplicates()
df = df.dropna(subset=["house_price_inr"])

for col in ["has_garage", "has_pool"]:
    df[col] = df[col].astype(int)

X = df.drop(columns=["house_price_inr"])
y = df["house_price_inr"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 3. Train models with different complexity
models = {
    "Linear Regression": LinearRegression(),
    "Polynomial Degree 2": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        LinearRegression()
    ),
    "Polynomial Degree 3": make_pipeline(
        PolynomialFeatures(degree=3, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_mse = mean_squared_error(y_train, train_predictions)
    test_mse = mean_squared_error(y_test, test_predictions)

    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    results.append({
        "Model": name,
        "Training MSE": train_mse,
        "Testing MSE": test_mse,
        "Training R2": train_r2,
        "Testing R2": test_r2,
        "Train-Test MSE Gap": test_mse - train_mse
    })

    print("\n==========", name, "==========")
    print("Training MSE:", train_mse)
    print("Testing MSE:", test_mse)
    print("Training R2:", train_r2)
    print("Testing R2:", test_r2)

# 4. Comparison table
comparison = pd.DataFrame(results)

print("\n========== BIAS-VARIANCE COMPARISON ==========")
print(comparison.to_string(index=False))

# 5. Save results
results_dir = BASE_DIR / "results"
graphs_dir = results_dir / "graphs"

graphs_dir.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    results_dir / "bias_variance_comparison.csv",
    index=False
)

# 6. Plot training and testing MSE
x = np.arange(len(comparison))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    comparison["Training MSE"],
    width,
    label="Training MSE"
)

plt.bar(
    x + width / 2,
    comparison["Testing MSE"],
    width,
    label="Testing MSE"
)

plt.xticks(x, comparison["Model"], rotation=15)
plt.ylabel("Mean Squared Error")
plt.title("Bias-Variance Analysis")
plt.legend()
plt.tight_layout()

plt.savefig(
    graphs_dir / "bias_variance_analysis.png"
)

plt.show()

print("\nBias-Variance Analysis completed successfully!")
