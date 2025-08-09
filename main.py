import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import imblearn
from imblearn.over_sampling import SMOTE

# Generate synthetic data
data = {
    'employee_id': range(1, 101),
    'age': np.random.randint(25, 60, 100),
    'department': np.random.choice(['Sales', 'Marketing', 'Engineering', 'HR'], 100),
    'salary': np.random.randint(50000, 150000, 100),
    'satisfaction_level': np.random.rand(100),
    'performance_rating': np.random.rand(100),
    'projects_worked': np.random.randint(1, 6, 100),
    'years_at_company': np.random.randint(1, 10, 100),
    'training_hours': np.random.randint(10, 100, 100),
    'promotions': np.random.randint(0, 3, 100),
    'attrition': np.random.choice([0, 1], 100, p=[0.8, 0.2]) # Imbalanced dataset
}

df = pd.DataFrame(data)

# Preprocessing
le = LabelEncoder()
df['department'] = le.fit_transform(df['department'])

X = df.drop(['employee_id', 'attrition'], axis=1)
y = df['attrition']

# Handle imbalanced data using SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_resampled, test_size=0.3, random_state=42)

# Train a Logistic Regression model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Example: Predict attrition risk for new employees (using the same scaled data for demonstration)
new_employees = pd.DataFrame({
    'age': [30, 40, 35],
    'department': [0, 1, 2], # Encoded departments
    'salary': [60000, 80000, 70000],
    'satisfaction_level': [0.7, 0.5, 0.8],
    'performance_rating': [0.6, 0.9, 0.7],
    'projects_worked': [3, 4, 2],
    'years_at_company': [2, 5, 3],
    'training_hours': [40, 60, 30],
    'promotions': [0, 1, 0]
})

new_employees_scaled = scaler.transform(new_employees) # Use the SAME scaler fitted on training data

attrition_probabilities = model.predict_proba(new_employees_scaled)[:, 1] # Probability of attrition (class 1)

print("\nAttrition Probabilities for New Employees:")
for i, prob in enumerate(attrition_probabilities):
    print(f"Employee {i+1}: {prob:.4f}")