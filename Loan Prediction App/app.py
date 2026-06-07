from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load model and encoder securely
with open('loan_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('label_encoder.pkl', 'rb') as le_file:
    label_encoder = pickle.load(le_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Safely extract values from the form inputs
            no_of_dependents = int(request.form['no_of_dependents'])
            education_raw = request.form['education']
            self_employed_raw = request.form['self_employed']
            income_annum = float(request.form['income_annum'])
            loan_amount = float(request.form['loan_amount'])
            loan_term = float(request.form['loan_term'])
            cibil_score = float(request.form['cibil_score'])
            residential_assets = float(request.form['residential_assets'])
            commercial_assets = float(request.form['commercial_assets'])
            luxury_assets = float(request.form['luxury_assets'])
            bank_asset_value = float(request.form['bank_asset_value'])

            # 2. Transform categorical values using your saved LabelEncoder
            # Custom fallback handling to prevent crashing on unforeseen runtime data
            education = int(label_encoder.transform([education_raw])[0]) if education_raw in label_encoder.classes_ else 0
            self_employed = int(label_encoder.transform([self_employed_raw])[0]) if self_employed_raw in label_encoder.classes_ else 0

            # 3. Format features to align precisely with your XGBoost training structure
            # (Note: Check if your training schema includes 'loan_id'. If excluded, omit from list below)
            features = [
                no_of_dependents, education, self_employed, income_annum,
                loan_amount, loan_term, cibil_score, residential_assets,
                commercial_assets, luxury_assets, bank_asset_value
            ]
            
            # Convert to numpy array and reshape for prediction
            final_features = np.array(features).reshape(1, -1)
            
            # 4. Make prediction
            prediction = model.predict(final_features)
            
            # 5. Map prediction values back to plain text labels
            if prediction[0] == 0:
                result = "Congratulations! The Loan is likely to be Approved."
            else:
                result = "Application Status: Loan is Disapproved based on current risk factors."

            return render_template('index.html', prediction_text=result)

        except Exception as e:
            return render_template('index.html', prediction_text=f"Error processing input: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)