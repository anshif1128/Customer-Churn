import os
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="visualizations",
    static_url_path="/visualizations"
)

# Load the saved model pipeline
MODEL_PATH = os.path.join("models", "best_model.joblib")
model_pipeline = None

if os.path.exists(MODEL_PATH):
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        print(f"Successfully loaded best model from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"WARNING: Model not found at {MODEL_PATH}. Please run train.py first.")

@app.route("/")
def home():
    # List generated visualization filenames
    vis_dir = "visualizations"
    images = []
    if os.path.exists(vis_dir):
        images = [f for f in os.listdir(vis_dir) if f.endswith(".png")]
    return render_template("index.html", images=images)

@app.route("/predict", methods=["POST"])
def predict():
    global model_pipeline
    
    # Reload model if it wasn't loaded (e.g. if trained after starting server)
    if model_pipeline is None:
        if os.path.exists(MODEL_PATH):
            model_pipeline = joblib.load(MODEL_PATH)
        else:
            return jsonify({"error": "Model not trained yet. Please run train.py first."}), 500
            
    try:
        # Get JSON request data
        data = request.get_json()
        
        # Prepare data for prediction (must match features in training)
        customer_df = pd.DataFrame([{
            "Gender": data.get("Gender"),
            "Age": int(data.get("Age")),
            "Tenure": int(data.get("Tenure")),
            "InternetService": data.get("InternetService"),
            "Contract": data.get("Contract"),
            "PaymentMethod": data.get("PaymentMethod"),
            "MonthlyCharges": float(data.get("MonthlyCharges")),
            "TotalCharges": float(data.get("TotalCharges"))
        }])
        
        # Predict using pipeline
        prediction = model_pipeline.predict(customer_df)[0]
        probabilities = model_pipeline.predict_proba(customer_df)[0]
        
        churn_prob = float(probabilities[1])
        stay_prob = float(probabilities[0])
        
        return jsonify({
            "success": True,
            "prediction": "Yes" if prediction == 1 else "No",
            "churn_probability": round(churn_prob * 100, 2),
            "stay_probability": round(stay_prob * 100, 2),
            "best_model_name": model_pipeline.named_steps['model'].__class__.__name__
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    # Start web app locally
    print("Starting Customer Churn Prediction Web UI...")
    app.run(debug=True, port=5000)
