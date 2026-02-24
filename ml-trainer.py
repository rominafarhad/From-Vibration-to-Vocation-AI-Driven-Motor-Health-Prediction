import numpy as np
import pandas as pd
from sklearn.svm import SVC
import joblib

# 1. Prepare Training Data (Feature Extraction)
# In real projects, we collect hundreds of these samples.
# Here we simulate features: [Mean_Amplitude, Max_Peak, Standard_Deviation]
features = np.array([
    [0.1, 0.2, 0.05],  # Healthy Sample 1
    [0.12, 0.22, 0.06], # Healthy Sample 2
    [0.5, 0.9, 0.2],   # Faulty Sample 1 (High vibration)
    [0.45, 0.85, 0.18]  # Faulty Sample 2 (High vibration)
])

# Labels: 0 = Healthy, 1 = Faulty
labels = np.array([0, 0, 1, 1])

# 2. Train the Machine Learning Model
model = SVC(kernel='linear')
model.fit(features, labels)

# 3. Save the Trained Model
joblib.dump(model, 'motor_ai_model.pkl')
print("🤖 AI Model Trained and Saved as 'motor_ai_model.pkl'")