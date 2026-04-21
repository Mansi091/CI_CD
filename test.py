# test.py

import joblib
from sklearn.datasets import load_iris

# Load the saved .pkl model
try:
    model = joblib.load("model.pkl")
    print("✅ Model loaded successfully!")
except:
    print("❌ Error: model.pkl not found!")
    exit(1)

# Load dataset
data = load_iris()
X = data.data

# Take one sample for testing
sample = X[0].reshape(1, -1)

# Make prediction
prediction = model.predict(sample)

print("✅ Test passed!")
print("Predicted class:", prediction)