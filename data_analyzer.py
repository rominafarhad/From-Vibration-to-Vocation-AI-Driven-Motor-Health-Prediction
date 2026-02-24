import joblib
import numpy as np
import pandas as pd

# Load the AI model
model = joblib.load('motor_ai_model.pkl')

# Load and process your real data
data = pd.read_csv('motor_raw_data.csv')
vibration = data['amplitude'].values

# Extract features for AI (Mean, Max, Std)
current_features = np.array([[
    np.mean(np.abs(vibration)),
    np.max(np.abs(vibration)),
    np.std(vibration)
]])

# 🤖 AI Prediction
prediction = model.predict(current_features)
result = "CRITICAL (Detected by AI)" if prediction[0] == 1 else "HEALTHY (Detected by AI)"

print(f"Final Decision: {result}")