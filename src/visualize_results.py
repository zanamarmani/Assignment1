
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib
import pandas as pd
import os

os.makedirs("results/plots", exist_ok=True)

def plot_confusion_matrix(y_true, y_pred, model_name="Model"):
    """Confusion Matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    save_path = f"results/plots/{model_name}_confusion_matrix.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion Matrix saved at: {save_path}")

def plot_roc_curve(y_true, y_prob, model_name="Model"):
    """ ROC Curve"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], color='navy', lw=2, linestyle='--')
    plt.title(f"{model_name} - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    save_path = f"results/plots/{model_name}_roc_curve.png"
    plt.savefig(save_path)
    plt.close()
    print(f" ROC Curve saved at: {save_path}")

def plot_feature_importance(model, feature_names, top_n=15):
    """ Feature Importance for Random Forest"""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        plt.figure(figsize=(8,5))
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices], palette="viridis")
        plt.title("Top Feature Importances (RandomForest)")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        save_path = "results/plots/feature_importance.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Feature Importance plot saved at: {save_path}")
    else:
        print(" Feature importance not available for this model.")

# Main Script
if __name__ == "__main__":
    print(" Loading model and test data...")
    pipeline = joblib.load("models/rf_cpu.pkl")
    test = pd.read_csv("data/Bank_preprocessed.csv")
    X_test = test.drop("y", axis=1)
    y_test = test["y"]
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    plot_confusion_matrix(y_test, y_pred, "Final_Random_Forest")
    plot_roc_curve(y_test, y_prob, "Final_Random_Forest")
    model = pipeline.named_steps["model"]
    feature_names = X_test.columns
    plot_feature_importance(model, feature_names)
    print("\n All plots generated successfully! Check 'results/plots/' folder.")
