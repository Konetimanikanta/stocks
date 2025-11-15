import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_stock_data(ticker, period="1y"):
    """
    Fetch historical stock data for a given ticker.
    
    Args:
        ticker (str): Stock ticker symbol
        period (str): Time period to fetch data for
    
    Returns:
        pd.DataFrame: Historical stock data
    """
    stock = yf.Ticker(ticker)
    data = stock.history(period=period)
    return data

def get_available_stocks():
    """
    Get a list of commonly traded stocks.
    
    Returns:
        dict: Dictionary of stock tickers and company names
    """
    return {
        'AAPL': 'Apple Inc.',
        'MSFT': 'Microsoft Corporation',
        'GOOGL': 'Alphabet Inc.',
        'AMZN': 'Amazon.com Inc.',
        'META': 'Meta Platforms Inc.',
        'TSLA': 'Tesla Inc.',
        'JPM': 'JPMorgan Chase & Co.',
        'JNJ': 'Johnson & Johnson',
        'V': 'Visa Inc.',
        'WMT': 'Walmart Inc.'
    }

def preprocess_data(df):
    """
    Preprocess stock data for visualization and modeling.
    
    Args:
        df (pd.DataFrame): Raw stock data
    
    Returns:
        pd.DataFrame: Preprocessed data with additional features
    """
    # Calculate moving averages
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    
    # Calculate daily returns
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Calculate RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Drop rows with NaN values
    df = df.dropna()
    
    return df