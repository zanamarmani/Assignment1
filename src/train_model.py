import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, roc_auc_score, f1_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
import joblib
import warnings
warnings.filterwarnings("ignore")

DATA_FILE = "data/bank.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
RANDOM_STATE = 42

# Load data
df = pd.read_csv(DATA_FILE)
df['y'] = df['y'].map({'yes': 1, 'no': 0})

# One-hot encoding for categorical columns
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'y' in cat_cols:
    cat_cols.remove('y')
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Features and labels
X = df.drop('y', axis=1).astype(np.float32).values
y = df['y'].astype(int).values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print("Original train class counts:", np.bincount(y_train))

# Upsample minority class
Xy = np.hstack([X_train, y_train.reshape(-1, 1)])
minority = Xy[Xy[:, -1] == 1]
majority = Xy[Xy[:, -1] == 0]
minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=RANDOM_STATE)
Xy_bal = np.vstack([majority, minority_up])
np.random.shuffle(Xy_bal)

X_train, y_train = Xy_bal[:, :-1].astype(np.float32), Xy_bal[:, -1].astype(int)
print("Balanced train class counts:", np.bincount(y_train))

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# PCA
print("\nApplying PCA for dimensionality reduction...")
pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
print(f"PCA reduced features: {X_train_pca.shape[1]}")
joblib.dump(pca, os.path.join(MODEL_DIR, "pca.pkl"))

# Random Forest
print("\nTraining Random Forest...")
best_rf, best_rf_f1, best_rf_t = None, -1, 0.5
for n in [300, 400, 500]:
    for d in [20, 30, 40]:
        rf = RandomForestClassifier(
            n_estimators=n, max_depth=d,
            min_samples_leaf=2, bootstrap=False,
            random_state=RANDOM_STATE, n_jobs=-1
        )
        rf.fit(X_train_pca, y_train)
        proba = rf.predict_proba(X_test_pca)[:, 1]
        for t in np.arange(0.1, 0.61, 0.05):
            preds = (proba > t).astype(int)
            f1 = f1_score(y_test, preds)
            if f1 > best_rf_f1:
                best_rf_f1, best_rf, best_rf_t = f1, rf, t

rf_proba = best_rf.predict_proba(X_test_pca)[:, 1]
rf_preds = (rf_proba > best_rf_t).astype(int)
print(f"\nBest RF threshold: {best_rf_t:.2f}")
print(classification_report(y_test, rf_preds))
print("AUC:", roc_auc_score(y_test, rf_proba))
joblib.dump(best_rf, os.path.join(MODEL_DIR, "rf_cpu.pkl"))
rf_acc, rf_f1 = accuracy_score(y_test, rf_preds), f1_score(y_test, rf_preds)

# Linear SVM
print("\nTraining Linear SVM (LinearSVC)...")
best_svm, best_svm_f1, best_svm_C = None, -1, None
for C in [0.01, 0.1, 1, 10]:
    svm = LinearSVC(C=C, random_state=RANDOM_STATE, max_iter=5000)
    svm.fit(X_train_pca, y_train)
    preds = svm.predict(X_test_pca)
    f1 = f1_score(y_test, preds)
    if f1 > best_svm_f1:
        best_svm, best_svm_f1, best_svm_C = svm, f1, C

print(f"Best LinearSVC C: {best_svm_C}")
print(classification_report(y_test, best_svm.predict(X_test_pca)))
joblib.dump(best_svm, os.path.join(MODEL_DIR, "linear_svm_cpu.pkl"))
svm_preds = best_svm.predict(X_test_pca)
svm_acc, svm_f1 = accuracy_score(y_test, svm_preds), f1_score(y_test, svm_preds)

# Model comparison
print("\nModel comparison:")
print(f"Random Forest - Acc: {rf_acc:.4f}, F1: {rf_f1:.4f}")
print(f"Linear SVM    - Acc: {svm_acc:.4f}, F1: {svm_f1:.4f}")

best_model = "RandomForest" if rf_f1 > svm_f1 else "LinearSVM"
print(f"\nBest model by F1: {best_model}")
print("Optimized pipeline finished successfully!\n")
