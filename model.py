import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

def train_models(df):
    df = df.copy()

    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df = df.drop(['Time'], axis=1)

    normal = df[df.Class == 0]
    X_train = normal.drop('Class', axis=1)

    # Isolation Forest
    iso = IsolationForest(contamination=0.0017, random_state=42)
    iso.fit(X_train)

    # Autoencoder
    input_dim = X_train.shape[1]
    input_layer = Input(shape=(input_dim,))
    encoder = Dense(16, activation="relu")(input_layer)
    encoder = Dense(8, activation="relu")(encoder)
    decoder = Dense(16, activation="relu")(encoder)
    decoder = Dense(input_dim, activation="linear")(decoder)

    autoencoder = Model(inputs=input_layer, outputs=decoder)
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(X_train, X_train, epochs=3, batch_size=32, shuffle=True, verbose=1)

    print("✅ Model training complete!")
    
    return iso, autoencoder, scaler


def predict(iso, autoencoder, scaler, data):
    data = data.copy()

    data['Amount'] = scaler.transform(data[['Amount']])
    data = data.drop(['Time'], axis=1)

    X = data.drop('Class', axis=1, errors='ignore')

    # Isolation Forest score
    iso_scores = -iso.decision_function(X)
    iso_scores = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())

    # Autoencoder score
    recon = autoencoder.predict(X)
    mse = np.mean(np.power(X - recon, 2), axis=1)
    mse = (mse - mse.min()) / (mse.max() - mse.min())

    # Hybrid score
    hybrid_score = 0.4 * iso_scores + 0.6 * mse

    # Final prediction
    preds = [1 if x > 0.5 else 0 for x in hybrid_score]

    return preds