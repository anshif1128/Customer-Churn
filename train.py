import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Import algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Evaluation metrics
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

def train_and_evaluate():
    # 1. Load data
    filepath = os.path.join("data", "customer_churn_data.csv")
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}. Please run generate_data.py first.")
        return
        
    df = pd.read_csv(filepath)
    
    # 2. Data Cleaning
    # Convert TotalCharges to numeric, coerce errors (turn spaces or non-numeric into NaN)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    
    # Define features and target
    X = df.drop(columns=["CustomerID", "Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0}) # Map Target: Churn Yes -> 1, No -> 0
    
    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 4. Define Preprocessing Pipeline
    # Numerical features
    num_features = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")), # Handle missing values in TotalCharges
        ("scaler", StandardScaler()) # Scale features
    ])
    
    # Categorical features
    cat_features = ["Gender", "InternetService", "Contract", "PaymentMethod"]
    cat_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
    ])
    
    # Column transformer
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features)
    ])
    
    # 5. Define Models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100, max_depth=7),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Support Vector Machine": SVC(random_state=42, probability=True)
    }
    
    results = {}
    trained_pipelines = {}
    
    print("--- Training Models ---")
    for name, model in models.items():
        # Create pipeline with preprocessing and the model
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        }
        
        trained_pipelines[name] = pipeline
        print(f"Finished training {name}. Accuracy: {accuracy:.4f}")
        
    # 6. Display Comparison Table
    results_df = pd.DataFrame(results).T
    print("\n--- Model Performance Comparison ---")
    print(results_df.round(4))
    
    # Save comparison report to a CSV file
    os.makedirs("models", exist_ok=True)
    results_df.to_csv(os.path.join("models", "model_comparison.csv"))
    
    # 7. Select and Save the Best Model
    # Select based on test accuracy
    best_model_name = results_df["Accuracy"].idxmax()
    best_pipeline = trained_pipelines[best_model_name]
    best_accuracy = results_df.loc[best_model_name, "Accuracy"]
    
    print(f"\nBest performing model: {best_model_name} with Accuracy of {best_accuracy:.4f}")
    
    # Save the best model pipeline (includes the preprocessor and the model)
    model_path = os.path.join("models", "best_model.joblib")
    joblib.dump(best_pipeline, model_path)
    print(f"Saved the best pipeline to {model_path}")
    
    # Print classification report for best model
    print(f"\n--- Detailed Classification Report ({best_model_name}) ---")
    y_pred_best = best_pipeline.predict(X_test)
    print(classification_report(y_test, y_pred_best, target_names=["Stay", "Churn"]))

if __name__ == "__main__":
    train_and_evaluate()
