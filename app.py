import numpy as np
from flask import Flask, render_template, request
import joblib
from sklearn.datasets import load_diabetes

app = Flask(__name__)

model = joblib.load('best_model.joblib')
diabetes = load_diabetes()
feature_names = diabetes.feature_names
@app.route('/')
def home():
    return render_template('index.html', feature_names=feature_names)
@app.route('/predict', methods=['POST'])
def predict():
    input_values = [float(request.form[feature]) for feature in feature_names]
    input_array = np.array(input_values).reshape(1, -1)
    prediction = model.predict(input_array)[0]
    return render_template('result.html', prediction=prediction)
if __name__ == '__main__':
    app.run(debug=True)