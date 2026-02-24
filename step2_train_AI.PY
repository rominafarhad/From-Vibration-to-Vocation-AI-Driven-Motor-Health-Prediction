from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import pandas as pd

# Load dataset
df = pd.read_csv('motor_training_data.csv')
X = df.drop('Label', axis=1) # ویژگی‌ها
y = df['Label'] # برچسب‌ها (سالم/خراب)

# Train a Random Forest (یک مدل هوش مصنوعی قوی‌تر از قبلی)
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# Save the brain!
joblib.dump(model, 'motor_ai_brain.pkl')
print("🤖 AI Brain is now trained and ready!")