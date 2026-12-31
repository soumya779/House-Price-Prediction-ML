# House Price Prediction Using Supervised Machine Learning

## 1. Project Overview

House Price Prediction is a supervised machine learning project that predicts house prices based on different features such as area, number of bedrooms, bathrooms, location score, house age, and other property details.

The main objective of this project is to apply different regression algorithms and compare their performance to identify the most suitable model for predicting house prices.

## 2. Objectives

- Predict house prices using supervised machine learning.
- Understand and implement different regression algorithms.
- Compare Simple Linear, Multiple Linear, and Polynomial Regression.
- Implement Batch, Stochastic, and Mini-Batch Gradient Descent.
- Analyse the bias-variance trade-off.
- Evaluate model performance using standard evaluation metrics.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## 4. Dataset Description

The dataset contains 4,200 house records and 12 columns.

Important features include:

| Feature | Description |
|---|---|
| area_sqft | Total house area |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| location_score | Location quality score |
| age_years | Age of the house |
| distance_city_km | Distance from the city |
| lot_size_sqft | Total plot size |
| has_garage | Garage availability |
| has_pool | Swimming pool availability |
| renovation_years_ago | Years since renovation |
| house_price_inr | Target house price |

The `house_id` column is removed because it is only an identifier.

## 5. Machine Learning Algorithms

### A. Simple Linear Regression
Uses a single independent variable, `area_sqft`, to predict house prices.

### B. Multiple Linear Regression
Uses multiple independent variables to predict house prices.

### C. Polynomial Regression
Uses polynomial features to capture nonlinear relationships between house features and prices.

Two polynomial degrees are tested:
- Degree 2
- Degree 3

### D. Gradient Descent
Three optimization approaches are implemented:
- Batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Mini-Batch Gradient Descent

## 6. Model Evaluation Metrics

The models are evaluated using:

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared Score (R²)
- Adjusted R-squared Score

These metrics help measure prediction error and model performance.

## 7. Model Comparison Results

| Model | R² Score | RMSE |
|---|---:|---:|
| Simple Linear Regression | 0.5625 | 8,184,696.70 |
| Multiple Linear Regression | 0.9178 | 3,548,650.29 |
| Polynomial Regression (Degree 2) | 0.9664 | 2,267,044.53 |
| Polynomial Regression (Degree 3) | 0.9646 | 2,326,733.71 |

**Best-performing model:** Polynomial Regression (Degree 2), based on the current test results.

## 8. Bias-Variance Analysis

Bias-variance analysis is performed to understand how well the models generalize to unseen data.

The results show that Polynomial Regression Degree 2 has a good balance between training and testing performance. Degree 3 has slightly better training performance but a larger training-testing error gap.

## 9. Project Structure

```text
House-Price-Prediction-ML/
│
├── dataset/
│   └── house_data.csv
│
├── src/
│   ├── gradient_descent.py
│   └── bias_variance.py
│
├── results/
│   ├── graphs/
│   │   ├── gradient_descent_convergence.png
│   │   ├── gradient_descent_training_time.png
│   │   └── bias_variance_analysis.png
│   │
│   ├── gradient_descent_comparison.csv
│   └── bias_variance_comparison.csv
│
├── main.py
├── model_comparison.csv
├── simple_linear_regression.png
├── model_comparison.png
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Step 1: Clone or open the project

Open the project folder in VS Code.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install required libraries

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn
```

### Step 5: Run the main project

```bash
python main.py
```

### Step 6: Run additional experiments

```bash
python src/gradient_descent.py
python src/bias_variance.py
```

## 11. Conclusion

This project demonstrates how supervised machine learning regression algorithms can be used to predict house prices.

Different regression models were implemented and evaluated. Based on the test results, Polynomial Regression Degree 2 achieved the highest R² score of approximately 0.9664 and the lowest RMSE among the four compared regression models.

The bias-variance analysis also indicates that Degree 2 provides a good balance between training and testing performance.

Therefore, Polynomial Regression Degree 2 is the best-performing model among the evaluated regression models for this dataset.

## 12. Future Scope

- Develop a web application for house price prediction.
- Allow users to enter house details and receive predicted prices.
- Experiment with additional algorithms such as Random Forest Regression and Decision Tree Regression.
- Improve prediction accuracy using hyperparameter tuning and additional data.

---

**Project Title:** House Price Prediction Using Supervised Machine Learning

**Domain:** Artificial Intelligence and Machine Learning

**Programming Language:** Python