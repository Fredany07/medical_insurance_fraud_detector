import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# Set seed for exact reproducibility
np.random.seed(42)

# 1. Simulate Normal Transactions (Majority Class: 9,950 orders)
n_normal = 9950
normal_data = {
    'transaction_amount': np.random.lognormal(mean=5.5, sigma=1.0, size=n_normal), # Normal distribution of part prices
    'account_age_days': np.random.randint(10, 1500, size=n_normal),
    'ip_distance_miles': np.random.exponential(scale=50, size=n_normal), # Usually order close to home
    'orders_last_24h': np.random.poisson(lam=1.0, size=n_normal),
    'is_fraud': 0
}

# 2. Simulate Fraudulent Transactions (Minority Class: 50 orders - 0.5% of data)
n_fraud = 50
fraud_data = {
    'transaction_amount': np.random.lognormal(mean=8.5, sigma=0.5, size=n_fraud), # Highly expensive items (e.g., engines)
    'account_age_days': np.random.randint(0, 5, size=n_fraud), # Fraudsters often use fresh accounts
    'ip_distance_miles': np.random.exponential(scale=1500, size=n_fraud), # High distance (IP spoofing/VPNs)
    'orders_last_24h': np.random.poisson(lam=4.0, size=n_fraud), # Rapid successive checkout attempts
    'is_fraud': 1
}

# Combine into a single DataFrame and shuffle
df = pd.concat([pd.DataFrame(normal_data), pd.DataFrame(fraud_data)]).sample(frac=1).reset_index(drop=True)

# Separate Features (X) and Target (y)
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']

# CRITICAL: Use a stratified split. 
# This ensures the tiny 0.5% of fraud is distributed equally between training and testing data.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

print(f"Dataset generated with {len(df)} records.")
print("Fraud percentage in Training Data:")
print(y_train.value_counts(normalize=True) * 100)
pipeline = Pipeline([
    ('scaler', StandardScaler()), # L1 requires all features to be on the same scale
    ('classifier', LogisticRegression(
        penalty='l1',            # Here is our L1 Regularization!
        solver='liblinear',      # 'liblinear' is a required solver for L1 in scikit-learn
        class_weight='balanced', # This forces the model to care 200x more about the rare fraud cases
        random_state=42,
        C=1.0                    # C is the inverse of regularization strength (lower = more features zeroed out)
    ))
])

# 2. Train the model (The L1 penalty and weight balancing happen right here)
pipeline.fit(X_train, y_train)

# 3. Make predictions on our test data
y_pred = pipeline.predict(X_test)

# 4. Let's see how it did!
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
new_transactions = pd.DataFrame([{
    'transaction_amount': 4500.00,  # High-value order (e.g., an engine block)
    'account_age_days': 2,          # Account created 48 hours ago
    'ip_distance_miles': 800.0,     # IP address is far from the shipping address
    'orders_last_24h': 3            # They've tried checking out a few times
}])

# 2. Make a hard prediction (Outputs an array of 0s and 1s)
# The pipeline scales the data automatically before predicting!
hard_predictions = pipeline.predict(new_transactions)

# 3. Get the exact probabilities (Outputs an array of [Prob_Normal, Prob_Fraud])
probabilities = pipeline.predict_proba(new_transactions)

# 4. Display the results for the first transaction in our new dataset
is_fraud = hard_predictions[0]
fraud_confidence = probabilities[0][1] * 100 # Grabbing the probability of class 1

print("--- TRANSACTION EVALUATION ---")
if is_fraud == 1:
    print("🚨 ALERT: Transaction Flagged as FRAUD.")
else:
    print("✅ SUCCESS: Transaction is Normal.")

print(f"Model Confidence of Fraud: {fraud_confidence:.2f}%")