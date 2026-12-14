import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv("flood_data.csv")

# Input features
X = data[["rainfall", "water_level", "rise_rate"]]

# Output labels
y = data["flood_risk"]

# Convert text labels into numbers
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)

# Create AI model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("AQUASENSE AI MODEL")
print("------------------")
print("Model training completed!")
print("Test accuracy:", round(accuracy * 100, 2), "%")

# Save model
joblib.dump(model, "classical_flood_model.pkl")
joblib.dump(encoder, "flood_encoder.pkl")

# Prediction function
def predict_flood(rainfall, water_level, rise_rate):

    input_data = pd.DataFrame(
        [[rainfall, water_level, rise_rate]],
        columns=["rainfall", "water_level", "rise_rate"]
    )

    result = model.predict(input_data)[0]

    return encoder.inverse_transform([result])[0]