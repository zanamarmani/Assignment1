
# Bank Marketing Classification – Random Forest & Linear SVM

## Step-by-Step Flow

### Create & Activate Virtual Environment
Create a virtual environment and activate it:

# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate

> Always activate the venv before running any commands.

### Install Dependencies
Make sure requirements.txt contains:

pandas
numpy
scikit-learn
joblib

Install all dependencies inside the virtual environment:

pip install -r requirements.txt

###  Prepare Dataset
- Place the dataset bank.csv inside the data/ folder:  

project_folder/
├─ data/
│  └─ bank.csv
├─ train_models.py
├─ venv/
└─ models/

- Target column: y (yes = 1, no = 0)

### Run the Project
Run the training script inside the activated venv:

python train_models.py

This script will:
- Preprocess data (encoding, scaling, balancing, PCA)  
- Train Random Forest and Linear SVM  
- Evaluate models (Accuracy, F1-score, ROC-AUC)  
- Save trained models, scaler, and PCA in models/ folder  

### Saved Objects
| Object | Filename | Description |
|--------|----------|-------------|
| Random Forest | models/rf_cpu.pkl | Best Random Forest model |
| Linear SVM | models/linear_svm_cpu.pkl | Best LinearSVC model |
| Scaler | models/scaler.pkl | StandardScaler for preprocessing |
| PCA | models/pca.pkl | PCA transformer used for dimensionality reduction |

###  Using the Saved Models
Load and use the models inside the venv:

import joblib

# Load models and transformers
rf_model = joblib.load("models/rf_cpu.pkl")
svm_model = joblib.load("models/linear_svm_cpu.pkl")
scaler = joblib.load("models/scaler.pkl")
pca = joblib.load("models/pca.pkl")

# Preprocess new data
X_new_scaled = scaler.transform(X_new)
X_new_pca = pca.transform(X_new_scaled)

# Make predictions
rf_preds = rf_model.predict(X_new_pca)
svm_preds = svm_model.predict(X_new_pca)

### Notes
- Only Random Forest and Linear SVM are included.  
- Upsampling is applied only on training data.  
- PCA is used to reduce feature dimensionality.  
- F1-score is the primary evaluation metric due to class imbalance.  
- Always make sure venv is activated before running scripts or using models.
