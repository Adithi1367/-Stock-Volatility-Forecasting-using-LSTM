import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Download Stock Data


ticker = "AAPL"

df = yf.download(
    ticker,
    start="2010-01-01",
    end="2025-12-31"
)

df = df[['Close']]


# Calculate Daily Returns


df['Return'] = df['Close'].pct_change()

# Calculate Volatility
# 21-day rolling std


df['Volatility'] = df['Return'].rolling(21).std()

df.dropna(inplace=True)


# Keep only target column


data = df[['Volatility']]


# Scale


scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)


# Create Sequences


sequence_length = 30

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i-sequence_length:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

print("X Shape:", X.shape)
print("y Shape:", y.shape)


# Train Test Split


split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]


# Build LSTM Model


model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        input_shape=(X_train.shape[1], X_train.shape[2])
    )
)

model.add(Dropout(0.2))

model.add(
    LSTM(
        32,
        return_sequences=False
    )
)

model.add(Dropout(0.2))

model.add(Dense(16, activation='relu'))

model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()


# Early Stopping


early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# Train


history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)


# Predict


predictions = model.predict(X_test)


# Inverse Transform


predictions = scaler.inverse_transform(predictions)

y_test_actual = scaler.inverse_transform(y_test)


# Metrics


mae = mean_absolute_error(
    y_test_actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_actual,
        predictions
    )
)

print(f"MAE: {mae:.6f}")
print(f"RMSE: {rmse:.6f}")


# Plot Results


plt.figure(figsize=(12,6))

plt.plot(
    y_test_actual,
    label="Actual Volatility"
)

plt.plot(
    predictions,
    label="Predicted Volatility"
)

plt.title(
    f"{ticker} Volatility Forecasting"
)

plt.xlabel("Days")
plt.ylabel("Volatility")

plt.legend()

plt.show()