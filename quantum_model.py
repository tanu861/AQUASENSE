import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC


# Load flood datasetd
data = pd.read_csv("flood_data.csv")

X = data[["rainfall", "water_level", "rise_rate"]]
y = data["flood_risk"]

# Encode risk labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)

# Scale data for quantum circuits
scaler = MinMaxScaler(feature_range=(0, np.pi))

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create quantum feature map
feature_map = ZZFeatureMap(
    feature_dimension=3,
    reps=1,
    entanglement="linear"
)

# Create quantum kernel
quantum_kernel = FidelityQuantumKernel(
    feature_map=feature_map
)

# Create quantum classifier
quantum_model = QSVC(
    quantum_kernel=quantum_kernel
)

# Train quantum model
quantum_model.fit(X_train_scaled, y_train)

# Test quantum model
predictions = quantum_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print("AQUASENSE QUANTUM MODEL")
print("-----------------------")
print("Quantum training completed!")
print("Quantum test accuracy:",
      round(accuracy * 100, 2), "%")


# Flood prediction function
def predict_quantum(rainfall, water_level, rise_rate):

    input_data = pd.DataFrame(
        [[rainfall, water_level, rise_rate]],
        columns=["rainfall", "water_level", "rise_rate"]
    )

    scaled_data = scaler.transform(input_data)

    result = quantum_model.predict(scaled_data)[0]

    return encoder.inverse_transform([result])[0]