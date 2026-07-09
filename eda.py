import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda():
    # Set plotting style
    sns.set_theme(style="whitegrid")
    
    # 1. Load the dataset
    filepath = os.path.join("data", "customer_churn_data.csv")
    if not os.path.exists(filepath):
        print(f"Error: Dataset not found at {filepath}. Please run generate_data.py first.")
        return
        
    df = pd.read_csv(filepath)
    print("--- Dataset Information ---")
    print(df.info())
    print("\n--- Descriptive Statistics ---")
    print(df.describe(include='all'))
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    # Create directory for visualizations
    os.makedirs("visualizations", exist_ok=True)
    
    # 2. Visualizations
    
    # Plot 1: Churn Distribution (Pie Chart & Bar Chart)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Churn count bar plot
    sns.countplot(data=df, x="Churn", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[0], legend=False)
    axes[0].set_title("Customer Churn Counts", fontsize=14, pad=15)
    axes[0].set_ylabel("Number of Customers")
    
    # Percentage calculation for bar plot annotations
    total = len(df)
    for p in axes[0].patches:
        height = p.get_height()
        percentage = f'{100 * height / total:.1f}%'
        axes[0].annotate(percentage, (p.get_x() + p.get_width() / 2., height + 10),
                    ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Churn pie chart
    churn_counts = df["Churn"].value_counts()
    axes[1].pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', startangle=90, 
                 colors=["#2a9d8f", "#e76f51"], explode=(0, 0.05), textprops={'fontsize': 12, 'weight': 'bold'})
    axes[1].set_title("Customer Churn Percentage", fontsize=14, pad=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join("visualizations", "churn_distribution.png"), dpi=150)
    plt.close()
    print("Saved churn_distribution.png")

    # Plot 2: Churn by Contract Type and Internet Service
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    sns.countplot(data=df, x="Contract", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[0])
    axes[0].set_title("Churn by Contract Type", fontsize=14, pad=15)
    axes[0].set_xlabel("Contract Type")
    axes[0].set_ylabel("Count")
    
    sns.countplot(data=df, x="InternetService", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[1])
    axes[1].set_title("Churn by Internet Service", fontsize=14, pad=15)
    axes[1].set_xlabel("Internet Service")
    axes[1].set_ylabel("Count")
    
    plt.tight_layout()
    plt.savefig(os.path.join("visualizations", "churn_by_categories.png"), dpi=150)
    plt.close()
    print("Saved churn_by_categories.png")

    # Plot 3: Numerical Features Distribution by Churn Status
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Age Boxplot
    sns.boxplot(data=df, x="Churn", y="Age", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[0], legend=False)
    axes[0].set_title("Age Distribution by Churn Status", fontsize=13, pad=10)
    
    # Tenure Boxplot
    sns.boxplot(data=df, x="Churn", y="Tenure", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[1], legend=False)
    axes[1].set_title("Tenure Distribution by Churn Status", fontsize=13, pad=10)
    
    # Monthly Charges Boxplot
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges", hue="Churn", palette=["#2a9d8f", "#e76f51"], ax=axes[2], legend=False)
    axes[2].set_title("Monthly Charges Distribution by Churn Status", fontsize=13, pad=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join("visualizations", "numerical_features_by_churn.png"), dpi=150)
    plt.close()
    print("Saved numerical_features_by_churn.png")

    # Plot 4: Correlation Matrix for Numerical Columns
    plt.figure(figsize=(8, 6))
    
    # Create copy and temporarily map Churn for correlation check
    corr_df = df.copy()
    corr_df["Churn_Numeric"] = corr_df["Churn"].map({"Yes": 1, "No": 0})
    # Clean the numeric data for correlation calculation
    corr_df["TotalCharges"] = pd.to_numeric(corr_df["TotalCharges"], errors='coerce')
    corr_df["TotalCharges"] = corr_df["TotalCharges"].fillna(corr_df["TotalCharges"].median())
    
    numeric_cols = ["Age", "Tenure", "MonthlyCharges", "TotalCharges", "Churn_Numeric"]
    corr = corr_df[numeric_cols].corr()
    
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix (Numerical Features & Churn)", fontsize=14, pad=15)
    
    plt.tight_layout()
    plt.savefig(os.path.join("visualizations", "correlation_matrix.png"), dpi=150)
    plt.close()
    print("Saved correlation_matrix.png")
    
    print("Exploratory Data Analysis completed. Visualizations saved in 'visualizations/' folder.")

if __name__ == "__main__":
    perform_eda()
