import sys
import os
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

try:
    with open('health_model.pkl', 'rb') as f:
        saved_data = pickle.load(f)
    model = saved_data['model']
    feature_names = saved_data['feature_names']
except FileNotFoundError:
    print("\n[ERROR] 'health_model.pkl' not found!")
    print("Please run 'health_model_build.py' first.\n")
    exit()

@app.route('/')
def index():
    # Pass the feature names to the HTML form
    return render_template('index.html', feature_names=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = []
        
        # Collect data from the form
        for feature in feature_names:
            val = request.form.get(feature)
            if not val:
                val = 0 # Default if empty
            input_data.append(float(val))
        
        # Make Prediction
        prediction = model.predict([input_data])[0]
        
        # Interpret Result
        if prediction == 1:
            res_text = "Outcome: Positive (Sick)"
            res_color = "#f81b02" # Red
        else:
            res_text = "Outcome: Negative (Healthy)"
            res_color = "#07fa6c" # Green
        
        return render_template('index.html', 
                               prediction_text=res_text,
                               result_color=res_color,
                               feature_names=feature_names)
                               
    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f"Error: {str(e)}",
                               feature_names=feature_names)

if __name__ == '__main__':
    app.run(debug=True)