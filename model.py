import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend to prevent GUI errors
import matplotlib.pyplot as plt
import re
import datetime

from sklearn.model_selection import train_test_split, learning_curve
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb # <<< IMPORT XGBOOST
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer 

# --- 1. LOAD DATA ---
file_path = "used_csv_data.csv"
try:
    data = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: File not found at '{file_path}'")
    print("Please make sure your CSV file is in the same folder and named correctly.")
    exit()

# --- 2. DATA CLEANING & FEATURE ENGINEERING ---
print(f"Original data shape: {data.shape}")
data = data.drop(['S.No.', 'Name', 'Location', 'New_Price'], axis=1, errors='ignore')
data = data.dropna(subset=['Price'])
print(f"Data shape after dropping rows with no price: {data.shape}")

def clean_numeric_string(value):
    if pd.isna(value):
        return np.nan
    s_val = str(value).lower().replace('null', '').strip()
    match = re.search(r'([\d\.]+)', s_val)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return np.nan
    return np.nan

data['Mileage'] = data['Mileage'].apply(clean_numeric_string)
data['Engine'] = data['Engine'].apply(clean_numeric_string)
data['Power'] = data['Power'].apply(clean_numeric_string)

current_year = datetime.datetime.now().year
data['Car_Age'] = current_year - data['Year']
data = data.drop('Year', axis=1)

print("Data cleaning and feature engineering complete.")
print("\n" + "="*30 + "\n")

# --- 3. DEFINE FEATURES, TARGET, & PREPROCESSING ---
target = 'Price'
X = data.drop(target, axis=1)
y = data[target]

numerical_features = ['Kilometers_Driven', 'Car_Age', 'Mileage', 'Engine', 'Power', 'Seats']
categorical_features = ['Fuel_Type', 'Transmission', 'Owner_Type']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 4. CREATE AND TRAIN MODELS ---
pipeline_lr = Pipeline(steps=[('preprocessor', preprocessor),
                              ('model', LinearRegression())])

pipeline_lasso = Pipeline(steps=[('preprocessor', preprocessor),
                                 ('model', Lasso(alpha=0.1, random_state=42))]) 

# <<< NEW "SPECIAL" MODEL >>>
pipeline_xgb = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1))])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train all three models
print("Training Linear Regression model...")
pipeline_lr.fit(X_train, y_train)
print("Training Lasso Regression model...")
pipeline_lasso.fit(X_train, y_train)
print("Training XGBoost Regressor model...")
pipeline_xgb.fit(X_train, y_train)
print("Models trained successfully.")

# --- 5. FINAL MODEL COMPARISON ---
y_pred_lr = pipeline_lr.predict(X_test)
y_pred_lasso = pipeline_lasso.predict(X_test)
y_pred_xgb = pipeline_xgb.predict(X_test) # <<< XGBoost Prediction

# Calculate metrics for all
r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lasso = r2_score(y_test, y_pred_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
r2_xgb = r2_score(y_test, y_pred_xgb) # <<< XGBoost R-squared
mae_xgb = mean_absolute_error(y_test, y_pred_xgb) # <<< XGBoost MAE

print("\n" + "="*30)
print("--- FINAL MODEL COMPARISON ---")
print("--- Linear Regression (Baseline) ---")
print(f"  R-squared (R2): {r2_lr:.4f}")
print(f"  Mean Absolute Error (MAE): ₹{mae_lr:.2f} Lakhs")

print("\n--- Lasso Regression ---")
print(f"  R-squared (R2): {r2_lasso:.4f}")
print(f"  Mean Absolute Error (MAE): ₹{mae_lasso:.2f} Lakhs")

print("\n--- XGBoost Regressor (Advanced) ---")
print(f"  R-squared (R2): {r2_xgb:.4f}")
print(f"  Mean Absolute Error (MAE): ₹{mae_xgb:.2f} Lakhs")
print("="*30)

# --- 6. PLOT FEATURE IMPORTANCE (THE "SPECIAL" PART) ---
print("\nGenerating and saving XGBoost Feature Importance plot...")

# Get the trained preprocessor from the XGBoost pipeline
preprocessor_fitted = pipeline_xgb.named_steps['preprocessor']

# Get the one-hot encoded feature names
cat_features_out = preprocessor_fitted.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
all_feature_names = numerical_features + list(cat_features_out)

# Get the importance scores from the trained XGBoost model
importances = pipeline_xgb.named_steps['model'].feature_importances_

# Create a DataFrame for plotting
feature_importance_df = pd.DataFrame({
    'Feature': all_feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(10) # Get Top 10

# Plot horizontal bar chart
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Top 10 Most Important Features (XGBoost Model)")
plt.gca().invert_yaxis() # Display most important at the top
plt.tight_layout()
plt.savefig("xgboost_feature_importance.png")
# plt.show() # Removed to prevent GUI error

print("Feature Importance plot saved as 'xgboost_feature_importance.png'")
print("="*30)


# --- 7. PLOT RESIDUALS ---
print("\nGenerating and saving Residual Plots...")

residuals_lr = y_test - y_pred_lr
residuals_xgb = y_test - y_pred_xgb # Compare LR to XGB

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.scatter(y_test, residuals_lr, alpha=0.5, label='LR Residuals')
ax1.axhline(y=0, color='r', linestyle='--', lw=2)
ax1.set_xlabel("Actual Prices (in Lakhs)")
ax1.set_ylabel("Residual (Error) (in Lakhs)")
ax1.set_title("Linear Regression Residual Plot")
ax1.grid(True)

ax2.scatter(y_test, residuals_xgb, alpha=0.5, label='XGBoost Residuals', color='purple') # Changed
ax2.axhline(y=0, color='r', linestyle='--', lw=2)
ax2.set_xlabel("Actual Prices (in Lakhs)")
ax2.set_ylabel("Residual (Error) (in Lakhs)")
ax2.set_title("XGBoost Residual Plot") # Changed
ax2.grid(True)

plt.tight_layout()
plt.savefig("lr_vs_xgb_residual_comparison.png")
# plt.show() # Removed

print("Residual comparison plot saved as 'lr_vs_xgb_residual_comparison.png'")
print("="*30)


# --- 8. PLOT AND SAVE PREDICTIONS ---
print("\nGenerating and saving prediction plots...")

# Plot: XGBoost Predictions vs. Actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_xgb, alpha=0.5, label='Predictions', color='purple')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel("Actual Prices (in Lakhs)")
plt.ylabel("Predicted Prices (in Lakhs)")
plt.title("XGBoost: Actual vs. Predicted Prices")
plt.legend()
plt.grid(True)
plt.savefig("xgboost_predictions.png")
# plt.show() # Removed

print("XGBoost prediction plot saved as 'xgboost_predictions.png'")
print("="*30)


# --- 9. LEARNING CURVE VISUALIZATION ---
print("\nGenerating Learning Curves...")

def plot_learning_curve(estimator, title, X, y, ylim=None, cv=5, n_jobs=-1):
    plt.figure(figsize=(10, 6))
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score (R-squared)")
    
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, 
        train_sizes=np.linspace(.1, 1.0, 5),
        scoring='r2')
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    plt.grid()
    
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1,
                     color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
             label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
             label="Cross-validation score")
    
    plt.legend(loc="best")
    return plt

# Generate plot for Linear Regression
plot_learning_curve(pipeline_lr, "Learning Curve (Linear Regression)", X, y, ylim=(0.0, 1.01))
plt.savefig("linear_regression_learning_curve.png")
# plt.show() # Removed

# Generate plot for XGBoost
plot_learning_curve(pipeline_xgb, "Learning Curve (XGBoost Regressor)", X, y, ylim=(0.0, 1.01))
plt.savefig("xgboost_learning_curve.png")
# plt.show() # Removed

print("Learning curve plots saved. Script finished.")