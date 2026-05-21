import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("🚀 Disease Prediction Model Started")

# Load dataset
df = pd.read_csv("diabetes.csv")

print("\nDataset Loaded Successfully")
print(df.head())

# Target column
target_column = "Outcome"

# Split data
X = df.drop(target_column, axis=1)
y = df[target_column]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("\n📊 Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n✅ Disease Prediction Completed")