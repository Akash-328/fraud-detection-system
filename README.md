# Fraud Detection System

A hybrid anomaly detection system that flags suspicious credit card transactions, with a Flask web app for uploading transaction CSVs.

## How it works

- Isolation Forest scores how unusual each transaction is.
- Autoencoder (Keras, 16-8-16 layers) is trained on normal transactions only. A high reconstruction error means the transaction is unusual.
- Hybrid score = 0.4 × Isolation Forest + 0.6 × Autoencoder. Transactions scoring above 0.5 are flagged as fraud.

## Tech stack

Python, Flask, scikit-learn, TensorFlow/Keras, pandas, NumPy

## Dataset

[Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Download creditcard.csv and place it in the project root. It is not included in this repo because of its size.

## Run it

pip install -r requirements.txt
python app.py
Open http://127.0.0.1:5000, upload a CSV with the same columns as the dataset, and view the fraud summary.

## Results

TODO: add precision, recall and F1 from test_model.py