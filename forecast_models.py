import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def prepare_lstm_data(data, look_back=60):
    """
    Prepare data for LSTM model.
    
    Args:
        data (pd.DataFrame): Stock data
        look_back (int): Number of previous days to use for prediction
    
    Returns:
        tuple: (X, y) arrays for training
    """
    # Extract closing prices
    close_prices = data['Close'].values.reshape(-1, 1)
    
    # Normalize data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_prices = scaler.fit_transform(close_prices)
    
    # Create sequences
    X, y = [], []
    for i in range(look_back, len(scaled_prices)):
        X.append(scaled_prices[i-look_back:i, 0])
        y.append(scaled_prices[i, 0])
    
    return np.array(X), np.array(y), scaler

def train_lstm_model(data, look_back=60):
    """
    Train an LSTM model for stock price prediction.
    
    Args:
        data (pd.DataFrame): Stock data
        look_back (int): Number of previous days to use for prediction
    
    Returns:
        tuple: (trained model, scaler)
    """
    # Prepare data
    X, y, scaler = prepare_lstm_data(data, look_back)
    
    # Reshape X for LSTM [samples, time steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Build LSTM model
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=25))
    model.add(Dense(units=1))
    
    # Compile and fit model
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=25, batch_size=32, verbose=0)
    
    return model, scaler

def predict_future_prices(model, scaler, data, days_to_predict=7, look_back=60):
    """
    Predict future stock prices.
    
    Args:
        model: Trained LSTM model
        scaler: Fitted MinMaxScaler
        data (pd.DataFrame): Historical stock data
        days_to_predict (int): Number of days to predict
        look_back (int): Number of previous days to use for prediction
    
    Returns:
        np.array: Predicted prices
    """
    # Get the last look_back days
    last_sequence = data['Close'].values[-look_back:].reshape(-1, 1)
    
    # Scale the sequence
    scaled_sequence = scaler.transform(last_sequence)
    
    # Reshape for prediction
    current_sequence = np.reshape(scaled_sequence, (1, look_back, 1))
    
    # Predict future prices
    predictions = []
    for _ in range(days_to_predict):
        # Predict the next day
        next_price = model.predict(current_sequence)[0, 0]
        predictions.append(next_price)
        
        # Update the sequence
        current_sequence = np.reshape(
            np.append(current_sequence[:, 1:, :], [[next_price]], axis=1),
            (1, look_back, 1)
        )
    
    # Inverse transform to get actual prices
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    return predictions.flatten()