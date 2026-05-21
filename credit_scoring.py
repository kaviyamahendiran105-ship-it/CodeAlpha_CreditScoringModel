import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("🚀 Credit Scoring Model Started")

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("credit_data.csv", low_memory=False)

# clean column names
df.columns = df.columns.str.strip()

print("\nDataset Loaded Successfully")
print(df.head())

print("\nDataset Columns:")
print(df.columns)

# =========================
# 2. TARGET COLUMN
# =========================
target_column = "Credit_Score"

if target_column not in df.columns:
    print("❌ Target column not found!")
    print(df.columns.tolist())
    exit()

# =========================
# 3. SPLIT FEATURES & TARGET
# =========================
X = df.drop(target_column, axis=1)
y = df[target_column]

# =========================
# 4. REMOVE USELESS / HIGH CARDINALITY COLUMNS
# =========================
drop_cols = [
    "ID",
    "Customer_ID",
    "Name",
    "SSN",
    "Type_of_Loan"
]

X = X.drop(columns=drop_cols, errors="ignore")

# =========================
# 5. CLEAN MISSING VALUES
# =========================
X = X.dropna()
y = y.loc[X.index]

# =========================
# 6. ENCODE CATEGORICAL DATA
# =========================
cat_cols = X.select_dtypes(include=["object"]).columns
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# =========================
# 7. TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 8. SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 9. MODEL
# =========================
model = RandomForestClassifier()

model.fit(X_train, y_train)

# =========================
# 10. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 11. RESULTS
# =========================
print("\n📊 Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n✅ Credit Scoring Model Completed")
from sklearn.metrics import confusion_matrix

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))