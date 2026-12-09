from flask import Flask, render_template, request
import pandas as pd
from model import train_models, predict

app = Flask(__name__)

# Load dataset & train model once
print("📊 Loading dataset...")
df = pd.read_csv("creditcard.csv")

print("⚙️ Training model...")
iso, autoencoder, scaler = train_models(df)

print("✅ Model ready. Starting server...")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def get_prediction():
    file = request.files['file']
    data = pd.read_csv(file)

    preds = predict(iso, autoencoder, scaler, data)
    data['Fraud'] = preds

    fraud_count = sum(preds)
    total = len(preds)
    fraud_percent = (fraud_count / total) * 100

    # Get only fraud transactions
    fraud_data = data[data['Fraud'] == 1]

    return f"""
    <h2>💳 Fraud Detection Summary</h2>

    <p><b>Total Transactions:</b> {total}</p>
    <p><b>Fraudulent Transactions:</b> {fraud_count}</p>
    <p><b>Fraud Percentage:</b> {fraud_percent:.2f}%</p>

    <p>⚠️ Transactions flagged due to unusual patterns and anomaly detection.</p>

    <h3>🚨 Sample Fraud Transactions</h3>
    {fraud_data.head()[['Amount']].to_html()}

    <br><br>
    <a href="/">⬅️ Go Back</a>
    """

if __name__ == "__main__":
    app.run(debug=True)