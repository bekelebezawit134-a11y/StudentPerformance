from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

model_data = None
model = None
scaler = None
feature_columns = None
def load_model():
    """Load the trained model and scaler"""
    global model_data, model, scaler, feature_columns
    
    try:
        model_data = joblib.load('student_model.pkl')
        model = model_data['model']
        scaler = model_data['scaler']
        feature_columns = model_data['feature_columns']
        print("Model loaded successfully")
    except FileNotFoundError:
        print("Model file not found. Please train the model first.")
        return False
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
    
    return True

@app.route('/')
def home():
    """Home page"""
    return render_template('homepage.html')

@app.route('/predict')
def predict_page():
    """Prediction form page"""
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
       
        form_data = request.form.to_dict()
        
        input_data = {}
        for key, value in form_data.items():
            if key in feature_columns:
                try:
                    input_data[key] = float(value)
                except ValueError:
                    input_data[key] = 0.0
        
        for feature in feature_columns:
            if feature not in input_data:
                input_data[feature] = 0.0
      
        input_df = pd.DataFrame([input_data])
        X = input_df[feature_columns]
        X_scaled = scaler.transform(X)

        prediction = model.predict(X_scaled)[0]

        if prediction <= 0:
            grade_category = "Excellent (A)"
            grade_color = "#28a745"
        elif prediction <= 1:
            grade_category = "Good (B)"
            grade_color = "#58a9b5"
        elif prediction <= 2:
            grade_category = "Warning (C)"
            grade_color = "#e8c96d"
    
        else:
            grade_category = "Poor (F)"
            grade_color = "#dc3545"
        
        result_data = {
            'prediction': round(prediction, 2),
            'grade_category': grade_category,
            'grade_color': grade_color,
            'input_data': input_data
        }
        
        return render_template('result.html', result=result_data)
        
    except Exception as e:
        error_message = f"An error occurred during prediction: {str(e)}"
        return render_template('result.html', error=error_message)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        json_data = request.get_json()
        
        if not json_data:
            return jsonify({'error': 'No data provided'}), 400
        
        input_data = {}
        for feature in feature_columns:
            input_data[feature] = json_data.get(feature, 0.0)
        
       
        input_df = pd.DataFrame([input_data])
        
        X = input_df[feature_columns]
        X_scaled = scaler.transform(X)
        
        prediction = model.predict(X_scaled)[0]
        
        return jsonify({
            'prediction': round(prediction, 2),
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    """Model information page"""
    if model is None:
        return "Model not loaded", 500
    
    feature_importance = None
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        feature_importance = list(zip(feature_columns, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    return render_template('model_info.html', 
                         feature_importance=feature_importance,
                         feature_columns=feature_columns)

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy' if model is not None else 'unhealthy',
        'model_loaded': model is not None
    }
    return jsonify(status)

if __name__ == '__main__':
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please train the model first using: python model.py")