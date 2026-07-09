import pandas as pd
import numpy as np
import os

def generate_churn_dataset(num_records=1000, random_state=42):
    np.random.seed(random_state)
    
    # 1. Customer IDs
    customer_ids = [f"CUST-{1000 + i}" for i in range(num_records)]
    
    # 2. Gender
    gender = np.random.choice(["Male", "Female"], size=num_records)
    
    # 3. Age
    age = np.random.randint(18, 80, size=num_records)
    
    # 4. Tenure (months)
    tenure = np.random.randint(1, 73, size=num_records)
    
    # 5. Contract type
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], size=num_records, p=[0.5, 0.25, 0.25])
    
    # 6. Internet Service
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], size=num_records, p=[0.3, 0.5, 0.2])
    
    # 7. Payment Method
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=num_records,
        p=[0.4, 0.2, 0.2, 0.2]
    )
    
    # 8. Monthly Charges
    # Depend slightly on internet service
    monthly_charges = []
    for service in internet_service:
        if service == "Fiber optic":
            charge = np.random.uniform(70.0, 115.0)
        elif service == "DSL":
            charge = np.random.uniform(45.0, 75.0)
        else:
            charge = np.random.uniform(19.0, 25.0)
        monthly_charges.append(round(charge, 2))
    monthly_charges = np.array(monthly_charges)
    
    # 9. Total Charges (approx tenure * monthly_charges)
    total_charges = np.round(tenure * monthly_charges + np.random.normal(0, 10, size=num_records), 2)
    # Ensure no negative values
    total_charges = np.maximum(total_charges, monthly_charges)
    
    # Introduce some missing values (NaNs) in TotalCharges to simulate cleaning challenge
    missing_indices = np.random.choice(num_records, size=15, replace=False)
    total_charges_raw = total_charges.copy().astype(object)
    total_charges_raw[missing_indices] = np.nan
    
    # 10. Churn (Target)
    # Define a churn probability based on characteristics
    churn_prob = np.zeros(num_records)
    
    for i in range(num_records):
        prob = 0.15 # Baseline probability
        
        # Month-to-month contract is high risk
        if contract[i] == "Month-to-month":
            prob += 0.35
        elif contract[i] == "Two year":
            prob -= 0.10
            
        # Fiber optic has higher churn
        if internet_service[i] == "Fiber optic":
            prob += 0.15
            
        # Payment by Electronic check is high risk
        if payment_method[i] == "Electronic check":
            prob += 0.10
            
        # Short tenure is high risk
        if tenure[i] < 12:
            prob += 0.25
        elif tenure[i] > 36:
            prob -= 0.15
            
        # High monthly charges is higher risk
        if monthly_charges[i] > 80.0:
            prob += 0.10
            
        # Senior citizens (Age > 60) have slightly higher churn
        if age[i] > 60:
            prob += 0.05
            
        # Normalize and clip probabilities
        churn_prob[i] = np.clip(prob, 0.01, 0.99)
        
    churn = np.random.binomial(1, churn_prob)
    churn_label = np.where(churn == 1, "Yes", "No")
    
    # Create DataFrame
    df = pd.DataFrame({
        "CustomerID": customer_ids,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "InternetService": internet_service,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges_raw,
        "Churn": churn_label
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic customer churn dataset...")
    df = generate_churn_dataset(num_records=1000)
    
    # Save directory
    os.makedirs("data", exist_ok=True)
    filepath = os.path.join("data", "customer_churn_data.csv")
    df.to_csv(filepath, index=False)
    
    print(f"Dataset generated successfully and saved to: {filepath}")
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {round((df['Churn'] == 'Yes').mean() * 100, 2)}%")
    print(f"Missing values in 'TotalCharges': {df['TotalCharges'].isnull().sum()}")
