import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# 1. Load the saved pipeline
model_filename = 'fraud_detection_pipeline.pkl'

print(f"[Loading saved pipeline from {model_filename}....]")
try:
    with open(model_filename, 'rb') as f:
        pipeline = pickle.load(f)
    print("✓ Model loaded successfully!\n")
except FileNotFoundError:
    print(f"❌ Error: Could not find {model_filename}. Make sure you ran the training script first!")
    exit()

# 2. Create some completely NEW data
# IMPORTANT: Your new data MUST have the exact same column names in the exact same order as your training data.
new_claims_data = {
    'Claim_Amount': [1500, 45000, 3200],
    'Patient_Age': [25, 68, 45],
    'Hospital_Type': [1, 3, 2],
    'Previous_Claims': [0, 8, 2],
    'Treatment_Cost': [1200, 40000, 2500],
    'Days_Hospitalized': [1, 14, 3]
}

# Convert to Pandas DataFrame
new_claims_df = pd.DataFrame(new_claims_data)

print("--- NEW CLAIMS TO EVALUATE ---")
print(new_claims_df)
print("-" * 30 + "\n")

# 3. Predict Fraud!
# Notice how we don't scale the data here? The pipeline does it automatically!
predictions = pipeline.predict(new_claims_df)
probabilities = pipeline.predict_proba(new_claims_df)[:, 1] # Get probability for class 1 (Fraud)

# 4. Display the Results nicely
for i in range(len(new_claims_df)):
    claim_id = i + 1
    prob_percent = probabilities[i] * 100
    
    if predictions[i] == 1:
        status = "🚨 FRAUD ALERT"
    else:
        status = "✅ LEGITIMATE"
        
    print(f"Claim #{claim_id}:")
    print(f"  Status:      {status}")
    print(f"  Probability: {prob_percent:.2f}% chance of fraud")
    print()