import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load Data
filename = 'people_data.csv'
try:
    df = pd.read_csv(filename)
except FileNotFoundError:
    print(f"Error: '{filename}' not found. Make sure it is in this folder.")
    exit()

# 2. Data Cleaning
# Drop ID as it is not needed for prediction
if 'ID' in df.columns:
    df.drop('ID', axis=1, inplace=True)

# Fill missing values (using mean for vitals)
df.fillna(df.mean(), inplace=True)

# 3. Separate Features (X) and Target (Y)
# Target is 'DiseaseOutcome' (0 = Healthy, 1 = Sick)
Y = df['DiseaseOutcome']
X = df.drop('DiseaseOutcome', axis=1)

# 4. Train Model
# RandomForestClassifier is good for classification tasks
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, Y_train)
# 5. Save Model
# We save the model and the feature names to ensure the app works correctly
data_to_save = {
    'model': model,
    'feature_names': X.columns.tolist()
}

with open('health_model.pkl', 'wb') as f:
    pickle.dump(data_to_save, f)

print("Model saved as 'health_model.pkl'")