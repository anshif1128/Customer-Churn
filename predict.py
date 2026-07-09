import pandas as pd
import numpy as np
import os
import joblib

def get_interactive_input():
    print("\n--- Enter Customer Information ---")
    print("Press Enter without typing to use default values.")
    
    # Defaults
    defaults = {
        "Gender": "Female",
        "Age": 35,
        "Tenure": 6,
        "InternetService": "Fiber optic",
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.50,
        "TotalCharges": 513.00
    }
    
    # Inputs
    gender = input(f"Gender (Male/Female) [{defaults['Gender']}]: ").strip() or defaults['Gender']
    
    try:
        age_input = input(f"Age (18-99) [{defaults['Age']}]: ").strip()
        age = int(age_input) if age_input else defaults['Age']
    except ValueError:
        print("Invalid age. Using default.")
        age = defaults['Age']
        
    try:
        tenure_input = input(f"Tenure (months) [{defaults['Tenure']}]: ").strip()
        tenure = int(tenure_input) if tenure_input else defaults['Tenure']
    except ValueError:
        print("Invalid tenure. Using default.")
        tenure = defaults['Tenure']
        
    internet_service = input(f"Internet Service (DSL/Fiber optic/No) [{defaults['InternetService']}]: ").strip() or defaults['InternetService']
    contract = input(f"Contract (Month-to-month/One year/Two year) [{defaults['Contract']}]: ").strip() or defaults['Contract']
    payment_method = input(f"Payment Method (Electronic check/Mailed check/Bank transfer/Credit card) [{defaults['PaymentMethod']}]: ").strip() or defaults['PaymentMethod']
    
    try:
        monthly_charges_input = input(f"Monthly Charges [{defaults['MonthlyCharges']}]: ").strip()
        monthly_charges = float(monthly_charges_input) if monthly_charges_input else defaults['MonthlyCharges']
    except ValueError:
        print("Invalid monthly charges. Using default.")
        monthly_charges = defaults['MonthlyCharges']
        
    try:
        total_charges_input = input(f"Total Charges [{defaults['TotalCharges']}]: ").strip()
        total_charges = float(total_charges_input) if total_charges_input else defaults['TotalCharges']
    except ValueError:
        print("Invalid total charges. Using default.")
        total_charges = defaults['TotalCharges']
        
    # Return as DataFrame
    customer_df = pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "InternetService": internet_service,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])
    
    return customer_df

def main():
    model_path = os.path.join("models", "best_model.joblib")
    if not os.path.exists(model_path):
        print(f"Error: Trained model not found at {model_path}. Please run train.py first.")
        return
        
    # Load the best pipeline
    pipeline = joblib.load(model_path)
    
    # Determine if we can run interactively (terminal check)
    import sys
    is_interactive = sys.stdin.isatty()
    
    if is_interactive:
        customer_df = get_interactive_input()
    else:
        print("\nRunning in non-interactive mode. Using sample customer data:")
        customer_df = pd.DataFrame([{
            "Gender": "Female",
            "Age": 35,
            "Tenure": 6,
            "InternetService": "Fiber optic",
            "Contract": "Month-to-month",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.50,
            "TotalCharges": 513.00
        }])
        print(customer_df.to_string(index=False))
        
    # Run prediction
    prediction = pipeline.predict(customer_df)[0]
    probabilities = pipeline.predict_proba(customer_df)[0]
    
    # Class mapping: 0 -> Stay, 1 -> Churn
    result = "CHURN" if prediction == 1 else "STAY"
    churn_probability = probabilities[1] * 100
    
    print("\n=================================")
    print("       PREDICTION RESULT         ")
    print("=================================")
    print(f"Prediction: Customer is likely to {result}")
    print(f"Churn Probability: {churn_probability:.2f}%")
    print(f"Stay Probability: {100 - churn_probability:.2f}%")
    print("=================================")

if __name__ == "__main__":
    main()
