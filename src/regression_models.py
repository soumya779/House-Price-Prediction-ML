
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def evaluate_model(model, X_train, X_test, y_train, y_test):

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, test_predictions)
    mae = mean_absolute_error(y_test, test_predictions)
    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, test_predictions)

    n = len(y_test)
    p = X_test.shape[1]

    if n > p + 1:
        adjusted_r2 = 1 - (
            (1 - r2) * (n - 1) / (n - p - 1)
        )
    else:
        adjusted_r2 = np.nan

    return {
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Adjusted R2": adjusted_r2,
        "Training R2": r2_score(y_train, train_predictions)
    }


def simple_linear_regression(X_train, X_test, y_train, y_test):

    model = LinearRegression()

    model.fit(X_train, y_train)

    results = evaluate_model(
        model, X_train, X_test, y_train, y_test
    )

    return model, results


def multiple_linear_regression(
    X_train, X_test, y_train, y_test
):

    model = LinearRegression()

    model.fit(X_train, y_train)

    results = evaluate_model(
        model, X_train, X_test, y_train, y_test
    )

    return model, results


def polynomial_regression(
    X_train, X_test, y_train, y_test, degree=2
):

    model = make_pipeline(
        PolynomialFeatures(
            degree=degree,
            include_bias=False
        ),
        LinearRegression()
    )

    model.fit(X_train, y_train)

    results = evaluate_model(
        model, X_train, X_test, y_train, y_test
    )

    return model, results
