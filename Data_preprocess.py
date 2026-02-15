# Enhanced ADAS Data Preprocessing and EDA Pipeline

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# 1. Load Data
input_path = "ADAS_EV_Dataset.csv"
df = pd.read_csv(input_path)
df_raw = df.copy()  # Backup for auditing
print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Data Diagnostics
print(df.info())
print(df.isnull().sum())
print(df.describe().T)
print(df.nunique())

# 3. Cleaning
# Remove duplicates
df = df.drop_duplicates().reset_index(drop=True)
# Sort by timestamp if present
if "timestamp" in df.columns:
    df = df.sort_values("timestamp").reset_index(drop=True)
    print("Sorted dataset by timestamp")

# 4. Impute Missing Values
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

# 5. Encode Categorical Variables
encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))
    encoders[c] = le
print("Encoding complete for categorical columns")

# 6. Outlier Diagnostics and EDA Visualizations
plt.figure(figsize=(15,6))
df[num_cols].boxplot()
plt.title('Numeric Feature Boxplots')
plt.tight_layout()
plt.show()

# Target variable distribution
sns.countplot(x="ADAS_output", data=df)
plt.title("ADAS_output Class Distribution")
plt.show()

# 7. Correlation and Pairplot Analysis
corr = df[num_cols].corr()
plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

target = "ADAS_output"
sns.pairplot(
    df, 
    vars=["speed_kmh", "obstacle_distance", "lane_deviation", "acceleration_mps2"],
    hue=target, palette="tab10"
)
plt.suptitle("Feature Distributions by ADAS_output", y=1.02)
plt.show()

# 8. Feature Scaling (only for modeling)
scaler = StandardScaler()
scaled_cols = ["obstacle_distance", "speed_kmh", "lane_deviation", "acceleration_mps2"]
df[scaled_cols] = scaler.fit_transform(df[scaled_cols])

# 9. Feature Selection with XGBoost
X = df.drop(columns=[target, "timestamp"], errors="ignore")
y = df[target]
xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
xgb.fit(X, y)
importances = xgb.feature_importances_
features = pd.Series(importances, index=X.columns).sort_values(ascending=False)
print("XGBoost Feature Importances:")
print(features.head(10))
features.head(15).plot(kind='barh', title="XGBoost Top Feature Importances")
plt.show()

top_features = features.head(10).index.tolist()

# 10. Save Reduced Feature Set
reduced_df = df[top_features + [target]].copy()
reduced_df.to_csv("ADAS_FeatureSet.csv", index=False)
print(f"Reduced dataset shape: {reduced_df.shape}")
print(reduced_df.head())
