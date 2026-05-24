"""
ðŸŽ“ Student Performance Prediction - Enhanced Model Training Script
Trains KNN, SVM, and ANN models with hyperparameter tuning for better accuracy
"""

import os
import warnings
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import joblib

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 70)
print("ðŸŽ“ STUDENT PERFORMANCE PREDICTION - ENHANCED MODEL TRAINING")
print("=" * 70)

# ============================================================
# STEP 1: Load Dataset
# ============================================================
print("\n[1] Loading dataset...")
df = pd.read_csv("Student_performance_data-_.csv")
print(f"    âœ“ Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(f"    âœ“ Columns: {list(df.columns)}")

# ============================================================
# STEP 2: Data Preprocessing & Feature Engineering
# ============================================================
print("\n[2] Preprocessing and engineering features...")

# Create binary target (1=Pass, 0=Fail)
df['Pass'] = (df['GradeClass'] <= 2).astype(int)

# Define feature columns
FEATURE_COLS = [
    'Age', 'Gender', 'Ethnicity', 'ParentalEducation', 
    'StudyTimeWeekly', 'Absences', 'Tutoring', 'ParentalSupport',
    'Extracurricular', 'Sports', 'Music', 'Volunteering'
]

# Remove rows with missing values in feature columns
df_clean = df[FEATURE_COLS + ['Pass']].dropna()
print(f"    âœ“ After removing NaN: {df_clean.shape[0]} rows")

# Handle any remaining missing values with median
for col in FEATURE_COLS:
    if df_clean[col].isnull().any():
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

# Remove outliers using IQR method for numerical features
numerical_features = ['Age', 'StudyTimeWeekly', 'Absences']
for col in numerical_features:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]

print(f"    âœ“ After removing outliers: {df_clean.shape[0]} rows")
print(f"    âœ“ Features: {len(FEATURE_COLS)}")
print(f"    âœ“ Target distribution: {df_clean['Pass'].value_counts().to_dict()}")
print(f"    âœ“ Pass rate: {df_clean['Pass'].mean()*100:.1f}%")

# ============================================================
# STEP 3: Train-Test Split & Scaling
# ============================================================
print("\n[3] Splitting and scaling data...")

X = df_clean[FEATURE_COLS]
y = df_clean['Pass']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Use RobustScaler for better handling of outliers
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"    âœ“ Training set: {X_train_scaled.shape[0]} samples")
print(f"    âœ“ Test set: {X_test_scaled.shape[0]} samples")
print(f"    âœ“ Train/Test Pass Rate: {y_train.mean()*100:.1f}% / {y_test.mean()*100:.1f}%")

# ============================================================
# STEP 4: Hyperparameter Tuning & Model Training
# ============================================================
print("\n[4] Training models with hyperparameter tuning...")
results = []

# KNN with GridSearchCV
print("\n[4a] Tuning KNN...")
knn_params = {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance']}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5, scoring='f1')
knn_grid.fit(X_train_scaled, y_train)
knn_model = knn_grid.best_estimator_
knn_pred = knn_model.predict(X_test_scaled)
knn_acc = accuracy_score(y_test, knn_pred)
knn_auc = roc_auc_score(y_test, knn_model.predict_proba(X_test_scaled)[:, 1])
print(f"    âœ“ Best KNN params: {knn_grid.best_params_}")
print(f"    âœ“ KNN Accuracy: {knn_acc:.4f} | AUC: {knn_auc:.4f}")

# SVM with GridSearchCV
print("\n[4b] Tuning SVM...")
svm_params = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.001, 0.01]}
svm_grid = GridSearchCV(SVC(kernel='rbf', probability=True, random_state=42), 
                        svm_params, cv=5, scoring='f1')
svm_grid.fit(X_train_scaled, y_train)
svm_model = svm_grid.best_estimator_
svm_pred = svm_model.predict(X_test_scaled)
svm_acc = accuracy_score(y_test, svm_pred)
svm_auc = roc_auc_score(y_test, svm_model.predict_proba(X_test_scaled)[:, 1])
print(f"    âœ“ Best SVM params: {svm_grid.best_params_}")
print(f"    âœ“ SVM Accuracy: {svm_acc:.4f} | AUC: {svm_auc:.4f}")

# Random Forest for comparison
print("\n[4c] Tuning Random Forest...")
rf_params = {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, 15, None]}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, scoring='f1', n_jobs=-1)
rf_grid.fit(X_train_scaled, y_train)
rf_model = rf_grid.best_estimator_
rf_pred = rf_model.predict(X_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_model.predict_proba(X_test_scaled)[:, 1])
print(f"    âœ“ Best RF params: {rf_grid.best_params_}")
print(f"    âœ“ Random Forest Accuracy: {rf_acc:.4f} | AUC: {rf_auc:.4f}")

# Gradient Boosting for comparison
print("\n[4d] Tuning Gradient Boosting...")
gb_params = {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1], 'max_depth': [3, 5, 7]}
gb_grid = GridSearchCV(GradientBoostingClassifier(random_state=42), gb_params, cv=5, scoring='f1', n_jobs=-1)
gb_grid.fit(X_train_scaled, y_train)
gb_model = gb_grid.best_estimator_
gb_pred = gb_model.predict(X_test_scaled)
gb_acc = accuracy_score(y_test, gb_pred)
gb_auc = roc_auc_score(y_test, gb_model.predict_proba(X_test_scaled)[:, 1])
print(f"    âœ“ Best GB params: {gb_grid.best_params_}")
print(f"    âœ“ Gradient Boosting Accuracy: {gb_acc:.4f} | AUC: {gb_auc:.4f}")

# Enhanced ANN Model
print("\n[4e] Training Enhanced ANN...")
n_features = X_train_scaled.shape[1]
ann_model = Sequential([
    Dense(128, activation='relu', input_shape=(n_features,)),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

optimizer = Adam(learning_rate=0.001)
ann_model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy', 'AUC'])

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)

history = ann_model.fit(
    X_train_scaled, y_train,
    epochs=150, batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=0
)
ann_pred_prob = ann_model.predict(X_test_scaled, verbose=0).flatten()
ann_pred = (ann_pred_prob >= 0.5).astype(int)
ann_acc = accuracy_score(y_test, ann_pred)
ann_auc = roc_auc_score(y_test, ann_pred_prob)
print(f"    âœ“ ANN Accuracy: {ann_acc:.4f} | AUC: {ann_auc:.4f} | Epochs: {len(history.history['loss'])}")

# ============================================================
# STEP 5: Comprehensive Evaluation
# ============================================================
print("\n[5] Evaluating all models...")

models_data = [
    ('KNN', knn_pred, knn_model.predict_proba(X_test_scaled)[:, 1] if hasattr(knn_model, 'predict_proba') else None),
    ('SVM', svm_pred, svm_model.predict_proba(X_test_scaled)[:, 1] if hasattr(svm_model, 'predict_proba') else None),
    ('Random Forest', rf_pred, rf_model.predict_proba(X_test_scaled)[:, 1] if hasattr(rf_model, 'predict_proba') else None),
    ('Gradient Boosting', gb_pred, gb_model.predict_proba(X_test_scaled)[:, 1] if hasattr(gb_model, 'predict_proba') else None),
    ('ANN', ann_pred, ann_pred_prob)
]

results_list = []
print("\n" + "-"*70)
for model_name, predictions, proba in models_data:
    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions, zero_division=0)
    rec = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, proba) if proba is not None else 0.0
    
    results_list.append({
        'model': model_name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'auc': auc
    })
    print(f"{model_name:20} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

print("-"*70)

results_df = pd.DataFrame(results_list).set_index('model')

# Find best model by accuracy
best_model_name = results_df['accuracy'].idxmax()
best_acc = results_df.loc[best_model_name, 'accuracy']
print(f"\nðŸ† BEST MODEL: {best_model_name} with Accuracy: {best_acc:.4f}")
print("-"*70)

# ============================================================
# STEP 6: Save All Models and Artifacts
# ============================================================
print("\n[6] Saving models and artifacts...")
os.makedirs('models', exist_ok=True)

joblib.dump(knn_model, 'models/knn_model.pkl')
print("    âœ“ knn_model.pkl")

joblib.dump(svm_model, 'models/svm_model.pkl')
print("    âœ“ svm_model.pkl")

joblib.dump(rf_model, 'models/rf_model.pkl')
print("    âœ“ rf_model.pkl")

joblib.dump(gb_model, 'models/gb_model.pkl')
print("    âœ“ gb_model.pkl")

ann_model.save('models/ann_model.keras')
print("    âœ“ ann_model.keras")

joblib.dump(scaler, 'models/scaler.pkl')
print("    âœ“ scaler.pkl")

joblib.dump(FEATURE_COLS, 'models/feature_cols.pkl')
print("    âœ“ feature_cols.pkl")

joblib.dump(results_df, 'models/results_df.pkl')
print("    âœ“ results_df.pkl")

# ============================================================
# STEP 7: Batch Prediction on All Students
# ============================================================
print("\n[7] Making predictions on all students...")

# Prepare all data for prediction
df_all_clean = df[FEATURE_COLS + ['Pass', 'GPA', 'GradeClass']].dropna()
X_all = df_all_clean[FEATURE_COLS]
for col in FEATURE_COLS:
    if X_all[col].isnull().any():
        X_all[col].fillna(X_all[col].median(), inplace=True)

X_all_scaled = scaler.transform(X_all)

# Get predictions from all models
predictions_all = pd.DataFrame()
predictions_all['Student_ID'] = range(1, len(X_all) + 1)
predictions_all['KNN'] = knn_model.predict(X_all_scaled)
predictions_all['SVM'] = svm_model.predict(X_all_scaled)
predictions_all['Random_Forest'] = rf_model.predict(X_all_scaled)
predictions_all['Gradient_Boosting'] = gb_model.predict(X_all_scaled)
predictions_all['ANN'] = (ann_model.predict(X_all_scaled, verbose=0).flatten() >= 0.5).astype(int)

# Get probability predictions for ensemble
knn_proba = knn_model.predict_proba(X_all_scaled)[:, 1] if hasattr(knn_model, 'predict_proba') else predictions_all['KNN'].values
svm_proba = svm_model.predict_proba(X_all_scaled)[:, 1] if hasattr(svm_model, 'predict_proba') else predictions_all['SVM'].values
rf_proba = rf_model.predict_proba(X_all_scaled)[:, 1] if hasattr(rf_model, 'predict_proba') else predictions_all['Random_Forest'].values
gb_proba = gb_model.predict_proba(X_all_scaled)[:, 1] if hasattr(gb_model, 'predict_proba') else predictions_all['Gradient_Boosting'].values
ann_proba = ann_model.predict(X_all_scaled, verbose=0).flatten()

# Ensemble prediction (average of probabilities)
ensemble_proba = (knn_proba + svm_proba + rf_proba + gb_proba + ann_proba) / 5
predictions_all['Ensemble_Prediction'] = (ensemble_proba >= 0.5).astype(int)
predictions_all['Ensemble_Confidence'] = np.maximum(ensemble_proba, 1 - ensemble_proba) * 100

# Add actual results for comparison
predictions_all['Actual_Pass'] = df_all_clean['Pass'].values
predictions_all['GPA'] = df_all_clean['GPA'].values
predictions_all['GradeClass'] = df_all_clean['GradeClass'].values

# Majority vote for overall prediction
predictions_all['Models_Agree'] = (predictions_all[['KNN', 'SVM', 'Random_Forest', 'Gradient_Boosting', 'ANN']].sum(axis=1) >= 3).astype(int)
predictions_all['Prediction'] = predictions_all['Ensemble_Prediction']
predictions_all['Prediction_Label'] = predictions_all['Prediction'].map({0: 'FAIL', 1: 'PASS'})
predictions_all['Actual_Label'] = predictions_all['Actual_Pass'].map({0: 'FAIL', 1: 'PASS'})

# Calculate accuracy on all students
all_accuracy = (predictions_all['Prediction'] == predictions_all['Actual_Pass']).mean()
print(f"    âœ“ Ensemble Accuracy on All Students: {all_accuracy*100:.2f}%")
print(f"    âœ“ Total Students: {len(predictions_all)}")

# Save batch predictions
predictions_all.to_csv('models/batch_predictions.csv', index=False)
print("    âœ“ batch_predictions.csv")

print("\n" + "=" * 70)
print(" All models trained, evaluated, and saved successfully!")
print("=" * 70)
print(f"\nâœ… Models saved in ./models/")
print(f"âœ… Batch predictions saved: batch_predictions.csv")
print(f"\nYou can now run: streamlit run app.py")

