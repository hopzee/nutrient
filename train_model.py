import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Sample dataset (you can replace later with real data)
data = {
    "rainfall": [200, 50, 120, 300, 80],
    "temperature": [30, 40, 35, 28, 38],
    "vegetation": [0.8, 0.2, 0.5, 0.9, 0.3],
    "population_density": [500, 2000, 1000, 300, 1500],
    "risk": ["Low", "High", "Medium", "Low", "High"]
}

df = pd.DataFrame(data)

X = df.drop("risk", axis=1)
y = df["risk"]

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model saved!")