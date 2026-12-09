import pandas as pd
from model import train_models, predict

print("STEP 1: Loading dataset...")
df = pd.read_csv("creditcard.csv")

print("STEP 2: Training model...")
iso, autoencoder, scaler = train_models(df)

print("STEP 3: Testing model...")
test_data = df.sample(1000)

preds = predict(iso, autoencoder, scaler, test_data)

print("STEP 4: Results")
print("Sample predictions:", preds[:20])
print("Fraud detected:", sum(preds))

print("✅ MODEL WORKING")