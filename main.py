
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Load dataset
df = pd.read_csv("dataset/house_data.csv")

print("\n========== HOUSE PRICE PREDICTION ==========")
print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Remove unnecessary ID column
df = df.drop(columns=["house_id"])

# 3. Handle missing values
df = df.dropna(subset=["house_price_inr"])
df = df.drop_duplicates()

# Convert Boolean columns into numeric values
for col in ["has_garage", "has_pool"]:
    df[col] = df[col].astype(int)

# 4. Select input and target
X = df.drop(columns=["house_price_inr"])
y = df["house_price_inr"]

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 6. Evaluation function
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    n = len(y_test)
    if hasattr(model, "named_steps") and "polynomialfeatures" in model.named_steps:
        p = model.named_steps["polynomialfeatures"].n_output_features_
    else:
        p = X_test.shape[1]
    adjusted_r2 = (
        1 - (1 - r2) * (n - 1) / (n - p - 1)
        if n > p + 1 else np.nan
    )

    print(f"\n========== {name} ==========")
    print("MSE:", mse)
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)
    print("Adjusted R2:", adjusted_r2)

    return {
        "Model": name,
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Adjusted R2": adjusted_r2
    }

results = []

# 7. Simple Linear Regression
simple_model = LinearRegression()

simple_model.fit(
    X_train[["area_sqft"]],
    y_train
)

simple_predictions = simple_model.predict(
    X_test[["area_sqft"]]
)

results.append(evaluate_model(
    "Simple Linear Regression",
    LinearRegression(),
    X_train[["area_sqft"]],
    X_test[["area_sqft"]],
    y_train,
    y_test
))

# Plot simple regression
plt.figure(figsize=(8, 5))
plt.scatter(X_test["area_sqft"], y_test, alpha=0.5, label="Actual")
sorted_indices = np.argsort(X_test["area_sqft"].values)
plt.plot(
    X_test["area_sqft"].values[sorted_indices],
    simple_predictions[sorted_indices],
    label="Regression line",
    linewidth=2
)
plt.xlabel("House Area (sqft)")
plt.ylabel("House Price (INR)")
plt.title("Simple Linear Regression")
plt.legend()
plt.tight_layout()
plt.savefig("simple_linear_regression.png")
plt.show()

# 8. Multiple Linear Regression
multiple_model = LinearRegression()

results.append(evaluate_model(
    "Multiple Linear Regression",
    multiple_model,
    X_train,
    X_test,
    y_train,
    y_test
))

# 9. Polynomial Regression
for degree in [2, 3]:
    polynomial_model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )

    results.append(evaluate_model(
        f"Polynomial Regression Degree {degree}",
        polynomial_model,
        X_train,
        X_test,
        y_train,
        y_test
    ))

# 10. Compare models
comparison = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv("model_comparison.csv", index=False)

# 11. Model comparison graph
plt.figure(figsize=(10, 6))
sns.barplot(data=comparison, x="Model", y="R2 Score")
plt.xticks(rotation=20)
plt.title("Regression Model Comparison")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("\nProject executed successfully!")
print("Results saved in model_comparison.csv")
