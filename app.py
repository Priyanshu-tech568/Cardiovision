from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load the saved best model and feature names
with open('best_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Replace this with the actual feature names used during training
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        input_features = data.get('input_features')
        
        if not isinstance(input_features, list):
            return jsonify({'error': 'Invalid input features'}), 400
        
        input_data_df = pd.DataFrame([input_features], columns=feature_names)
        
        # Make a prediction
        prediction = model.predict(input_data_df)
        print(f"Received input features: {input_features}")
        print(f"Model prediction: {'[1] Identified' if prediction[0] == 1 else '[0] Unidentified'}")
        
        # Construct the plot image URL
        plot_url = '/static/images/accuracy_plot.png'
        
        return jsonify({
            'prediction': int(prediction[0]),
            'plot_url': plot_url
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
