# predict.py
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
#STEP 1: Load the saved model
def load_model(model_path="best_model.joblib"):
  model= joblib.load(model_path)
  return model
#STEP 2: Create a reusable prediction function
def make_prediction(model, input_data):
  prediction = model.predict(input_data)
  probabilities = model.predict_proba(input_data)
  result = "Mailgnant" if prediction[0]== 0 else
"Benign"
  return {
    "predictions": result,
    "probabilities": {
      "malignant":probabilities[0][0],
      "benign":probabilities[0][1]
    }
  }
#STEP 3:
