import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, recall_score
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
import joblib


df= pd.read_csv("ADAS_FeatureSet.csv")
print (df.shape)
print ("The columns in the dataset are ", list(df.columns))
df_relevant = df[['obstacle_distance','speed_kmh','lane_deviation','acceleration_mps2','ADAS_output']]
print ("The relevant features shape: {df_relevant.shape}")
print("\nRelevant columns:", list(df_relevant.columns))
print("\nADAS_output unique values:", sorted(df_relevant['ADAS_output'].unique()))
print("\nADAS_output distribution:")
print(df_relevant['ADAS_output'].value_counts().sort_index())

print(f"\nMissing values in relevant features:")
print(df_relevant.isnull().sum())

print("\nFeature statistics:")
print(df_relevant.describe())

df['risk_obstacle'] = (df['obstacle_distance'] < 15).astype(int)  # Close proximity (<15m)
df['risk_speed_lane'] = ((df['speed_kmh'] > 90) & (np.abs(df['lane_deviation']) > 0.7)).astype(int)  # High-speed drifting
df['risk_accel'] = (np.abs(df['acceleration_mps2']) > 2).astype(int)  # Sudden maneuvers (±2 m/s²)

df['total_risk'] = df['risk_obstacle'] + df['risk_speed_lane'] + df['risk_accel']

df['safety_score'] = 100 - (
    df['total_risk'] * 30 +                    # Discrete risks
    np.abs(df['lane_deviation']) * 25 +        # Continuous lane drift
    (df['speed_kmh'] / 120 * 25)               # Normalized speed risk
)

df['safety_score'] = df['safety_score'].clip(0, 100)
df_final = df[['obstacle_distance', 'speed_kmh', 'lane_deviation', 
               'acceleration_mps2', 'ADAS_output', 'safety_score']]

print("Safety score created!")
print(df_final['safety_score'].describe())
print("\nSafety score by ADAS_output:")
print(df_final.groupby('ADAS_output')['safety_score'].agg(['mean', 'std', 'count']))

corr_safety = df_final['safety_score'].corr(df_final['ADAS_output'])
print(f"\nSafety score vs ADAS_output correlation: {corr_safety:.3f}")

plt.figure(figsize=(10, 6))
sns.boxplot(data=df_final, x='ADAS_output', y='safety_score', palette='coolwarm')
plt.title('Safety Score Distribution by ADAS_output Class')
plt.xlabel('ADAS_output Class')
plt.ylabel('Safety Score (0-100)')
plt.tight_layout()
# plt.savefig('safety_by_class.png', dpi=300, bbox_inches='tight')
plt.show()


X = df_final[['obstacle_distance', 'speed_kmh', 'lane_deviation', 'acceleration_mps2']]
y = df_final['ADAS_output']

print("Feature matrix shape:", X.shape)
print("\nTarget distribution:")
print(y.value_counts().sort_index())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

print(f"\nOriginal features - mean/std for speed_kmh: {X['speed_kmh'].mean():.2f}/{X['speed_kmh'].std():.2f}")
print(f"Scaled features - mean/std for speed_kmh: {X_scaled['speed_kmh'].mean():.2f}/{X_scaled['speed_kmh'].std():.2f}")

#80/ 20 train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train_scaled, X_test_scaled, _, _ = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

unique_classes = sorted(y_train.unique())
n_classes = len(unique_classes)
print(f"\nTraining models for {n_classes} classes: {unique_classes}")


print("\nTraining XGBoost...")
if n_classes > 2:
    # Multi-class setup
    xgb_params = {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'num_class': n_classes,
        'objective': 'multi:softmax',
        'eval_metric': 'mlogloss',
        'random_state': 42,
        'n_jobs': -1
    }
else:
    # Binary or fewer classes
    xgb_params = {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'eval_metric': 'logloss' if n_classes == 2 else 'mlogloss',
        'random_state': 42,
        'n_jobs': -1
    }
xgb = XGBClassifier(**xgb_params)
xgb.fit(X_train_scaled, y_train)  # Uses scaled features

print("XGBoost trained!")
print("\nModel training complete!")


print("Generating XGBoost predictions...")
y_pred_xgb = xgb.predict(X_test_scaled)
y_pred_proba_xgb = xgb.predict_proba(X_test_scaled)

def evaluate_model_safe(y_true, y_pred, y_proba, model_name):
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print(f"{model_name} Performance on Test Set")
    return accuracy,f1

xgb_accuracy, xgb_f1 = evaluate_model_safe(y_test, y_pred_xgb, y_pred_proba_xgb, "XGBoost")

print ("The accuracy and F1 for XGBoost is: ",xgb_accuracy," ",xgb_f1)


highest_risk_class = max(unique_classes)
xgb_recall_risk = recall_score(y_test, y_pred_xgb, labels=[highest_risk_class], average=None, zero_division=0)[0]
print("Safety-Critical Performance (Highest Risk Class {highest_risk_class})")
print(f"XGB Recall: {xgb_recall_risk:.3f} (catches {xgb_recall_risk*100:.1f}% of emergencies)")


def visualize_xgb_results(y_test, y_pred_xgb, y_pred_proba_xgb, X_test, X, xgb_model, unique_classes):
    plt.figure(figsize=(8, 6))
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Blues', xticklabels=unique_classes, yticklabels=unique_classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('XGBoost Confusion Matrix')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    feature_importance = xgb_model.feature_importances_
    feature_names = X.columns
    sorted_idx = np.argsort(feature_importance)
    plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], align='center')
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
    plt.xlabel('Feature Importance')
    plt.title('XGBoost Feature Importance')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    for class_idx in unique_classes:
        class_mask = y_test == class_idx
        if np.sum(class_mask) > 0:
            plt.hist(y_pred_proba_xgb[class_mask, class_idx], alpha=0.5, label=f'Class {class_idx}', bins=20)
    plt.xlabel('Predicted Probability')
    plt.ylabel('Frequency')
    plt.title('XGBoost Predicted Probabilities by True Class')
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    misclassified = y_test != y_pred_xgb
    plt.scatter(X_test.loc[~misclassified, 'speed_kmh'], X_test.loc[~misclassified, 'obstacle_distance'], 
                c=y_test[~misclassified], marker='o', alpha=0.7, label='Correct', cmap='viridis')
    plt.scatter(X_test.loc[misclassified, 'speed_kmh'], X_test.loc[misclassified, 'obstacle_distance'], 
                c=y_test[misclassified], marker='x', s=100, alpha=1, label='Misclassified', cmap='viridis')
    plt.colorbar(label='True Class')
    plt.xlabel('Speed (km/h)')
    plt.ylabel('Obstacle Distance')
    plt.title('Classification Results: Speed vs Obstacle Distance')
    plt.legend()
    plt.tight_layout()
    plt.show()


visualize_xgb_results(
    y_test=y_test,
    y_pred_xgb=y_pred_xgb,
    y_pred_proba_xgb=y_pred_proba_xgb,
    X_test=X_test,
    X=X,
    xgb_model=xgb,
    unique_classes=unique_classes
)

xgb.save_model('xgboost_adas_model.json')

joblib.dump(scaler, 'adas_scaler.bin')
print("XGBoost model and scaler saved!")

