import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objs as go
import pandas as pd
from data_fetcher import fetch_stock_data, get_available_stocks, preprocess_data
from forecast_models import train_lstm_model, predict_future_prices

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=['assets/css/styles.css'])
server = app.server  # For deployment

# Get available stocks
available_stocks = get_available_stocks()

# Define the app layout
app.layout = html.Div([
    html.Div([
        html.H1("Stock Market Dashboard", className="header-title"),
        html.P("Visualize and forecast stock prices using machine learning", className="header-description")
    ], className="header"),
    
    html.Div([
        html.Div([
            html.Label("Select Stock"),
            dcc.Dropdown(
                id='stock-selector',
                options=[{'label': name, 'value': ticker} for ticker, name in available_stocks.items()],
                value='AAPL',
                className="dropdown"
            ),
            
            html.Label("Select Time Period"),
            dcc.RadioItems(
                id='period-selector',
                options=[
                    {'label': '1 Month', 'value': '1mo'},
                    {'label': '3 Months', 'value': '3mo'},
                    {'label': '6 Months', 'value': '6mo'},
                    {'label': '1 Year', 'value': '1y'},
                    {'label': '2 Years', 'value': '2y'}
                ],
                value='1y',
                className="radio-items"
            ),
            
            html.Label("Forecast Days"),
            dcc.Slider(
                id='forecast-days',
                min=1,
                max=30,
                step=1,
                value=7,
                marks={i: str(i) for i in range(1, 31, 5)},
                className="slider"
            ),
            
            html.Button("Update Forecast", id="update-button", className="button")
        ], className="control-panel"),
        
        html.Div([
            dcc.Tabs(id="tabs", value="price-tab", children=[
                dcc.Tab(label="Price Chart", value="price-tab"),
                dcc.Tab(label="Volume Chart", value="volume-tab"),
                dcc.Tab(label="Technical Indicators", value="technical-tab"),
                dcc.Tab(label="Forecast", value="forecast-tab")
            ]),
            html.Div(id="tab-content")
        ], className="chart-container")
    ], className="main-content")
])

# Callback to update tab content
@app.callback(
    Output("tab-content", "children"),
    [Input("tabs", "value"),
     Input("stock-selector", "value"),
     Input("period-selector", "value"),
     Input("forecast-days", "value"),
     Input("update-button", "n_clicks")]
)
def update_tab_content(active_tab, selected_stock, selected_period, forecast_days, n_clicks):
    # Fetch and preprocess data
    data = fetch_stock_data(selected_stock, selected_period)
    processed_data = preprocess_data(data)
    
    if active_tab == "price-tab":
        return create_price_chart(processed_data, selected_stock)
    elif active_tab == "volume-tab":
        return create_volume_chart(processed_data, selected_stock)
    elif active_tab == "technical-tab":
        return create_technical_chart(processed_data, selected_stock)
    elif active_tab == "forecast-tab":
        # Generate forecast
        model, scaler = train_lstm_model(processed_data)
        forecast = predict_future_prices(model, scaler, processed_data, forecast_days)
        return create_forecast_chart(processed_data, forecast, selected_stock, forecast_days)

# Helper functions to create charts
def create_price_chart(data, stock_name):
    fig = go.Figure()
    
    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close'],
        name="Price"
    ))
    
    # Moving averages
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['MA10'],
        mode='lines',
        name='MA10',
        line=dict(color='blue', width=1)
    ))
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['MA50'],
        mode='lines',
        name='MA50',
        line=dict(color='red', width=1)
    ))
    
    fig.update_layout(
        title=f"{stock_name} Price Chart",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white"
    )
    
    return dcc.Graph(figure=fig)

def create_volume_chart(data, stock_name):
    fig = go.Figure()
    
    # Volume bar chart
    colors = ['green' if row['Close'] >= row['Open'] else 'red' for _, row in data.iterrows()]
    
    fig.add_trace(go.Bar(
        x=data.index,
        y=data['Volume'],
        name="Volume",
        marker_color=colors
    ))
    
    fig.update_layout(
        title=f"{stock_name} Volume Chart",
        xaxis_title="Date",
        yaxis_title="Volume",
        template="plotly_white"
    )
    
    return dcc.Graph(figure=fig)

def create_technical_chart(data, stock_name):
    fig = go.Figure()
    
    # RSI chart
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['RSI'],
        mode='lines',
        name='RSI'
    ))
    
    # Add overbought/oversold lines
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
    
    fig.update_layout(
        title=f"{stock_name} RSI Indicator",
        xaxis_title="Date",
        yaxis_title="RSI",
        template="plotly_white"
    )
    
    return dcc.Graph(figure=fig)

def create_forecast_chart(historical_data, forecast_data, stock_name, forecast_days):
    fig = go.Figure()
    
    # Historical prices
    fig.add_trace(go.Scatter(
        x=historical_data.index,
        y=historical_data['Close'],
        mode='lines',
        name='Historical Price'
    ))
    
    # Forecasted prices
    last_date = historical_data.index[-1]
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days)
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=forecast_data,
        mode='lines',
        name='Forecast',
        line=dict(color='red', dash='dash')
    ))
    
    fig.update_layout(
        title=f"{stock_name} Price Forecast",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white"
    )
    
    return dcc.Graph(figure=fig)

# ... (keep all the code above the same)

if __name__ == '__main__':
    app.run(debug=True)