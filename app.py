
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Define the path to your model file
model_filename = 'logistic_regression_diabetes_model.joblib'

# Load the trained model
try:
    # Ensure the model file exists in the same directory or provide full path
    model = joblib.load(model_filename)
    print(f"Model '{model_filename}' loaded successfully.")
except FileNotFoundError:
    print(f"Error: '{model_filename}' not found. Please ensure the model file is in the current directory.")
    model = None
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    model = None


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Cannot make predictions.'}), 500

    try:
        data = request.get_json(force=True)

        # Ensure the input data is in a list of dictionaries for DataFrame conversion
        if not isinstance(data, list):
            data = [data]

        # Convert input data to DataFrame
        input_df = pd.DataFrame(data)

        # Ensure columns are in the same order as during training
        expected_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

        # Handle missing columns or extra columns gracefully
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = np.nan # Or a default value if appropriate
        input_df = input_df[expected_columns]

        # Impute missing values with the median (as done during training)
        cols_to_impute = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        median_values_for_api = {'Glucose': 117.0, 'BloodPressure': 72.0, 'SkinThickness': 29.0, 'Insulin': 125.0, 'BMI': 32.3}

        for col in cols_to_impute:
            if col in input_df.columns and input_df[col].isnull().any():
                input_df[col].fillna(median_values_for_api.get(col, input_df[col].median()), inplace=True)

        # Make prediction
        prediction = model.predict(input_df)
        probabilities = model.predict_proba(input_df)

        # Prepare response
        results = []
        for i in range(len(prediction)):
            results.append({
                'prediction': int(prediction[i]),
                'probability_no_diabetes': float(probabilities[i][0]),
                'probability_diabetes': float(probabilities[i][1])
            })

        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # This block is for running the Flask app directly outside of Colab/ngrok setup
    # For Colab with ngrok, the app is already started in a separate thread.
    # When running this file directly, it will serve on port 5000.
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
