# Used Car Price Prediction with XGBoost and Regression Models

## Overview
This project builds and compares multiple regression-based machine learning models for predicting used car prices.  
It includes data preprocessing, feature engineering, model training, evaluation, and visualization to identify the best-performing algorithm.

The key highlight is the **XGBoost Regressor**, a high-performance boosting algorithm, compared alongside **Linear Regression** and **Lasso Regression**.

## Dataset
The dataset file `used_csv_data.csv` contains information on used cars such as:
- Engine capacity
- Mileage
- Power
- Transmission type
- Fuel type
- Ownership details

The target variable is **Price** (in lakhs).

## Project Workflow

### 1. Data Loading
Loads the `used_csv_data.csv` file into a Pandas DataFrame.  
If missing, the script halts and prompts the user with an error message.

### 2. Data Cleaning and Feature Engineering
- Drops irrelevant columns: `S.No.`, `Name`, `Location`, `New_Price`.  
- Removes rows without target values (`Price`).  
- Cleans numeric text fields like `Mileage`, `Engine`, and `Power`.  
- Calculates **Car_Age** from the manufacturing year.

### 3. Feature Definition and Preprocessing
- Separates features (`X`) and target (`y`).  
- Standardizes numerical features using `StandardScaler`.  
- Encodes categorical columns using `OneHotEncoder`.  
- Combines transformations using a `ColumnTransformer`.

### 4. Model Pipelines
Three pipelines are configured with preprocessing:
- **Linear Regression** — baseline model.  
- **Lasso Regression** — linear model with L1 regularization.  
- **XGBoost Regressor** — tree-based ensemble learner for non-linear relationships.

### 5. Model Training and Evaluation
- Splits data into 80% training and 20% testing sets.  
- Computes metrics for all models:
  - R² (Coefficient of determination)  
  - MAE (Mean Absolute Error in lakhs)

Results are printed for comparison across models.

### 6. Feature Importance
Extracts top 10 most important features using the XGBoost model.  
Saves a horizontal bar plot as:
```xgboost_feature_importance.png```

### 7. Residual Analysis
Plots residuals of Linear Regression vs. XGBoost to evaluate prediction errors.  
Saves as:
```lr_vs_xgb_residual_comparison.png```

### 8. Prediction Visualization
Compares actual vs. predicted car prices using XGBoost.  
Saves as:
```xgboost_predictions.png```

### 9. Learning Curve Visualization
Generates learning curves to analyze bias–variance balance for both models.  
Files saved:
```linear_regression_learning_curve.png xgboost_learning_curve.png```

### Output Files

| File Name | Description |
|------------|-------------|
| xgboost_feature_importance.png | Top 10 XGBoost feature importances |
| lr_vs_xgb_residual_comparison.png | Residual distribution for model comparison |
| xgboost_predictions.png | Actual vs Predicted prices |
| linear_regression_learning_curve.png | Learning performance of Linear Regression |
| xgboost_learning_curve.png | Learning performance of XGBoost |

## Requirements
Install all required dependencies before running:
```pip install numpy pandas matplotlib scikit-learn xgboost```


## How to Run
1. Ensure the dataset file `used_csv_data.csv` is in the same directory.  
2. Run the script in a terminal or editor:
```python used_car_price_prediction.py```

3. Model training, evaluation, and plot generation occur automatically.

## Key Learnings
- Preprocessing significantly improves model accuracy.  
- XGBoost efficiently models complex non-linear relationships.  
- Visual diagnostics (feature importance, residuals, learning curves) provide valuable interpretability.


