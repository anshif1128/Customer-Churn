# Simple Customer Churn Prediction Project

This is a simple, clean, and comprehensive machine learning project for **Customer Churn Prediction**. It demonstrates the complete end-to-end data science lifecycle, from generating raw data, cleaning, and preprocessing it to training multiple ML classifiers and saving the best one for prediction.

This project is structured specifically to align with the curriculum workflow (EDA -> Preprocessing -> Feature Scaling -> ML Classifiers -> Model Selection -> Inference).

---

## Project Structure

- `generate_data.py`: Generates a synthetic dataset (`data/customer_churn_data.csv`) of 1,000 customers containing demographics, service details, charges, and a churn label with realistic correlations.
- `eda.py`: Performs Exploratory Data Analysis and saves graphs to the `visualizations/` folder.
- `train.py`: Handles data cleaning (missing value imputation), encoding, feature scaling, and trains 5 classifiers. Saves the best classifier to `models/best_model.joblib`.
- `predict.py`: Interactive command-line script to predict the churn probability of a customer.
- `app.py`: A Flask web server serving the interactive dashboard API.
- `templates/index.html`: Responsive, premium dark-mode frontend dashboard containing interactive sliders and prediction gauges.
- `churn_prediction.ipynb`: A step-by-step Jupyter Notebook containing all the steps for easy visualization and presentation (Google Colab / VS Code compatible).
- `requirements.txt`: Python library dependencies.

---

## Installation & Setup

1. Make sure Python 3 is installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### Step 1: Generate the Dataset
Create the customer dataset containing synthetic records:
```bash
python generate_data.py
```
*Outputs: `data/customer_churn_data.csv`*

### Step 2: Run Exploratory Data Analysis (EDA)
Generate statistics and visualizations:
```bash
python eda.py
```
*Outputs: Visualizations saved under the `visualizations/` directory:*
- `churn_distribution.png` (Pie and bar charts showing general churn rate)
- `churn_by_categories.png` (Analysis of churn based on Contract Type and Internet Service)
- `numerical_features_by_churn.png` (Box plots showing age, tenure, monthly charges distribution vs. churn status)
- `correlation_matrix.png` (Correlation heatmap of numerical variables)

### Step 3: Train and Evaluate Models
Train and compare the 5 algorithms:
```bash
python train.py
```
*Outputs:*
- Trains **Logistic Regression, Decision Tree, Random Forest, KNN, and SVM**.
- Displays a performance comparison table (Accuracy, Precision, Recall, F1-Score).
- Saves the best model pipeline to `models/best_model.joblib`.

### Step 4: Make Predictions
Run predictions on new customer profiles:
```bash
python predict.py
```
- In interactive terminal mode, it will prompt you for customer details (Gender, Age, Tenure, Contract, charges, etc.) to calculate their churn probability.
- In non-interactive mode, it defaults to running a prediction on a high-risk sample customer profile.

### Step 5: Run the Web UI (Interactive Dashboard)
Launch the interactive web server:
```bash
python app.py
```
*Outputs:*
- Starts the Flask development server on `http://127.0.0.1:5000`.
- Open that URL in your browser to access the premium interactive dashboard to adjust sliders, view dynamic gauge risk predictions, and inspect exploratory analytical charts.

---

## Key Insights and Features Used
- **Categorical Columns**: `Gender`, `InternetService`, `Contract`, `PaymentMethod`. (Cleaned & encoded using `OneHotEncoder`).
- **Numerical Columns**: `Age`, `Tenure`, `MonthlyCharges`, `TotalCharges`. (Scaled using `StandardScaler`).
- **Data Quality**: Imputation handles missing values in the `TotalCharges` column using median values.
