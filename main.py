import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

def upgrade_features(df):
    df = df.copy()

    df = df.sort_values(by=['state','year','month','day_of_month']).reset_index(drop=True)

    df['wind_cleaning_power'] = df['pm25']/(df['wind_speed_max']+1)

    df['pm25_3day_mean'] = df.groupby('state')['pm25'].transform(lambda x: x.rolling(3,min_periods=1).mean())

    df['pm25_velocity'] = df['pm25'] - df.groupby('state')['pm25'].shift(1).fillna(df['pm25'])
    
    return df

df_clean = pd.read_csv('ultimate_master_dataset.csv')

df_ml = df_clean.dropna(subset=['target_pm25']).copy()

df_ml = upgrade_features(df_ml)

df_train = df_ml[df_ml['year'] < 2025]
df_test = df_ml[df_ml['year'] >= 2025]

def cap_outlier_iqr_statewise(df, numeric_columns, group_col='state'):
    df_cleaned = df.copy()

    for state, group in df_cleaned.groupby(group_col):
        for col in numeric_columns:
            Q1 = group[col].quantile(0.25)
            Q3 = group[col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            mask = (df_cleaned[group_col] == state)
            df_cleaned.loc[mask, col] = np.clip(df_cleaned.loc[mask, col], lower_bound, upper_bound)

    # ✅ FIX 1: De-indented to ensure it processes all columns and states
    return df_cleaned
        
pollutant_weather_cols = ['pm25','pm10','o3','no2','so2','co']

# Cap outliers ONLY on the training data to prevent data leakage from the future
df_train_clean = cap_outlier_iqr_statewise(df_train, pollutant_weather_cols)


# Separate features (X) and target (y)
X_train = df_train_clean.drop(columns=['target_pm25'])
y_train = df_train_clean['target_pm25']

# Do the same separation for your 2025 test set (but DO NOT cap outliers on the test set)
X_test = df_test.drop(columns=['target_pm25'])
y_test = df_test['target_pm25']

# Define your column groupings
numeric_features = ['pm25','pm10','o3','no2','so2','co','so2_missing','co_missing','year','month','day_of_month','day_of_week','temp_mean','temp_min','temp_max','precipitation','wind_speed_max','wind_direction','wind_cleaning_power','pm25_3day_mean','pm25_velocity'] 
categorical_features = ['state']

# --- Step A: Numerical Pipeline ---
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),       # Fills remaining NaNs
    ('power', PowerTransformer(method='yeo-johnson')),   # Stabilizes variance and skewness
    ('scaler', StandardScaler())                         # Centers the data (Mean=0, Variance=1)
])

# --- Step B: Categorical Pipeline ---
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # Converts text to binary arrays
])

# --- Step C: Combine into ColumnTransformer ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- Step D: Construct the Master Pipeline ---
master_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', xgb.XGBRegressor(
        objective='reg:squarederror',    # 1. Back to standard stable error tracking
        max_depth=None,                     # 2. CRITICAL: Never leave depth unlimited for XGBoost (caps complex branching)
        n_estimators=400,                
        learning_rate=0.05,              # 3. Lowered slightly to smooth out learning steps
        subsample=0.8,
        colsample_bytree=0.8,            # 4. Increased slightly to support engineered features
        random_state=42, 
        n_jobs=-1
    ))
])
# --- Step F: Fit and Evaluate ---
print("Initiating Pipeline Training...")

# ✅ FIX 3: Actually fit (train) the pipeline on your historical data!
master_pipeline.fit(X_train, y_train)

# Extract the best pipeline version
best_pipeline = master_pipeline

# --- Step G: Final Test Set Evaluation ---
y_pred = best_pipeline.predict(X_test)

print("\n📊 --- Final Production Model Performance ---")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.2f} µg/m³")
print(f"Root Mean Squared Error (RMSE): {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} µg/m³")
print(f"Test R² Score: {r2_score(y_test, y_pred):.4f}")

model = best_pipeline.named_steps['model']

feature_names = best_pipeline.named_steps['preprocessor'].get_feature_names_out()
importance = model.feature_importances_

feat_imp = pd.DataFrame({'Feature':feature_names,'Importance':importance})

feat_imp = feat_imp.sort_values(by='Importance',ascending=False)

top_features = feat_imp.head(15)

plt.figure(figsize=(10,8))
plt.barh(top_features['Feature'],top_features['Importance'])
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top feature Importance")
plt.gca().invert_yaxis()
plt.show()

# Save the entire trained pipeline for your Streamlit App
joblib.dump(best_pipeline, 'aqi_prediction_pipeline.pkl')
print("\nPipeline saved successfully as 'aqi_prediction_pipeline.pkl'")