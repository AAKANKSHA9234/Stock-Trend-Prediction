import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from dash import Dash, dcc, html
from dash.dependencies import Input, Output, State
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# --- Configuration ---
TICKER_DEFAULT = 'RELIANCE.NS'
START_DATE_DEFAULT = '2020-01-01'
TODAY = pd.Timestamp.today().strftime('%Y-%m-%d')
MA_OPTIONS = [
    {'label': '20-Day MA (Short Term)', 'value': 20},
    {'label': '50-Day MA (Medium Term)', 'value': 50},
    {'label': '200-Day MA (Long Term)', 'value': 200}
]
MODEL_OPTIONS = [
    {'label': 'Linear Regression', 'value': 'LinearRegression'},
    {'label': 'Random Forest', 'value': 'RandomForest'},
    {'label': 'Support Vector Regressor', 'value': 'SVR'}
]

# --- Data Ingestion & Feature Engineering ---
def get_and_process_stock_data(ticker, start, end, ma_periods):
    """Download data, calculate moving averages and ML features."""
    if '.' not in ticker.upper() and ticker.isalpha():
        ticker = ticker.upper() + '.NS'
    
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        return pd.DataFrame()
    
    # Moving averages
    for period in ma_periods:
        df[f'MA_{period}'] = df['Close'].rolling(window=period).mean()
    
    # ML Features
    df['Return'] = (df['Close'] - df['Open']) / df['Open']
    df['HL_PCT'] = (df['High'] - df['Low']) / df['Close']
    df['Vol_Change'] = df['Volume'].diff().fillna(0)
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['Volatility'] = df['Return'].rolling(window=10).std()
    
    return df.reset_index()


# --- ML Model Training & Prediction ---
def train_predict_stock_model(df, model_name='LinearRegression', predict_days=1):
    df = df.copy()
    df['Next_Close'] = df['Close'].shift(-1)
    df = df.dropna()
    
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Return', 'HL_PCT', 'Vol_Change', 'MA_7', 'Volatility']
    X = df[features]
    y = df['Next_Close']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Choose model
    if model_name == 'LinearRegression':
        model = LinearRegression()
    elif model_name == 'RandomForest':
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:  # SVR
        model = SVR()
    
    model.fit(X_train, y_train)
    
    # Predict for existing dataset
    df['Predicted_Close'] = model.predict(X)
    
    # Next N days prediction (simple iterative)
    last_row = df[features].iloc[-1].values.reshape(1, -1)
    future_preds = []
    for _ in range(predict_days):
        pred = model.predict(last_row)[0]
        future_preds.append(pred)
        # Update last_row for next iteration (shift features)
        last_row[0][0] = last_row[0][3]  # Open <- Close
        last_row[0][1] = last_row[0][1]  # High unchanged
        last_row[0][2] = last_row[0][2]  # Low unchanged
        last_row[0][3] = pred            # Close <- predicted
        last_row[0][4] = last_row[0][4]  # Volume unchanged
        last_row[0][5] = (pred - last_row[0][0])/last_row[0][0]  # Return
        last_row[0][6] = (last_row[0][1] - last_row[0][2])/pred   # HL_PCT
        last_row[0][7] = 0  # Vol_Change
        last_row[0][8] = last_row[0][3]  # MA_7 approx
        last_row[0][9] = last_row[0][5]  # Volatility approx
    
    # Create future dataframe
    last_date = df['Date'].iloc[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=predict_days)
    df_future = pd.DataFrame({'Date': future_dates, 'Predicted_Close': future_preds})
    
    # Metrics
    mae = mean_absolute_error(y_test, model.predict(X_test))
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    
    return df, df_future, (mae, rmse)


# --- Dash App ---
app = Dash(__name__)

app.layout = html.Div(style={'backgroundColor':'#1E1E1E','color':'white','padding':'20px','fontFamily':'Arial, sans-serif'}, children=[
    html.H1('Advanced Stock ML Dashboard', style={'textAlign':'center','color':'#2ECC71','marginBottom':'30px'}),
    
    html.Div(style={'display':'flex','justifyContent':'space-around','alignItems':'center','marginBottom':'30px','padding':'15px','border':'1px solid #3A3A3A','borderRadius':'8px'}, children=[
        html.Div(children=[
            html.Label("Select Stock Ticker:", style={'display':'block','marginBottom':'5px','fontWeight':'bold'}),
            dcc.Dropdown(
                id='ticker-input',
                options=[
                    {'label': 'Reliance Industries (RELIANCE.NS)', 'value': 'RELIANCE.NS'},
                    {'label': 'TCS (TCS.NS)', 'value': 'TCS.NS'},
                    {'label': 'Infosys (INFY.NS)', 'value': 'INFY.NS'},
                    {'label': 'Apple (AAPL)', 'value': 'AAPL'}
                ],
                value='RELIANCE.NS', style={'color':'black','width':'250px'}
            )
        ]),
        html.Div(children=[
            html.Label("Date Range:", style={'display':'block','marginBottom':'5px','fontWeight':'bold'}),
            dcc.DatePickerRange(
                id='date-range-picker',
                start_date=START_DATE_DEFAULT,
                end_date=TODAY,
                min_date_allowed='2000-01-01',
                max_date_allowed=TODAY,
                style={'color':'black'}
            )
        ]),
        html.Div(children=[
            html.Label("Select Moving Averages (Days):", style={'display':'block','marginBottom':'5px','fontWeight':'bold'}),
            dcc.Dropdown(id='ma-selector', options=MA_OPTIONS, value=[20,50], multi=True, style={'color':'black','width':'250px'})
        ]),
        html.Div(children=[
            html.Label("Select ML Model:", style={'display':'block','marginBottom':'5px','fontWeight':'bold'}),
            dcc.Dropdown(id='model-selector', options=MODEL_OPTIONS, value='LinearRegression', style={'color':'black','width':'250px'})
        ]),
        html.Div(children=[
            html.Label("Predict Next N Days:", style={'display':'block','marginBottom':'5px','fontWeight':'bold'}),
            dcc.Slider(id='predict-days-slider', min=1, max=30, step=1, value=5,
                       marks={i:str(i) for i in range(1,31)}, tooltip={'placement':'bottom'})
        ])
    ]),
    
    html.Div(id='error-output', style={'color':'#E74C3C','textAlign':'center','marginBottom':'10px','fontWeight':'bold'}),
    dcc.Graph(id='stock-chart', style={'height':'650px','border':'1px solid #3A3A3A','borderRadius':'8px','marginBottom':'20px'}),
    html.Div(id='ml-metrics', style={'color':'#F1C40F','textAlign':'center','marginBottom':'20px','fontWeight':'bold'}),
    
    html.Div(style={'textAlign':'center','marginTop':'20px'}, children=[
        html.Button("Download CSV", id="btn_csv", n_clicks=0,
                    style={'padding':'10px','backgroundColor':'#3498DB','color':'white','borderRadius':'5px'}),
        dcc.Download(id="download-dataframe-csv")
    ]),
    
    dcc.Graph(id='volume-chart', style={'height':'280px','border':'1px solid #3A3A3A','borderRadius':'8px'}),
])


# --- Update Graph Callback ---
@app.callback(
    [Output('stock-chart','figure'),
     Output('volume-chart','figure'),
     Output('error-output','children'),
     Output('ml-metrics','children')],
    [Input('ticker-input','value'),
     Input('date-range-picker','start_date'),
     Input('date-range-picker','end_date'),
     Input('ma-selector','value'),
     Input('model-selector','value'),
     Input('predict-days-slider','value')]
)
def update_graph(selected_ticker, start_date, end_date, selected_ma_periods, model_name, predict_days):
    error_message = ""
    ma_periods = sorted([int(p) for p in (selected_ma_periods or [])])
    
    df = get_and_process_stock_data(selected_ticker, start_date, end_date, ma_periods)
    if df.empty:
        return go.Figure(), go.Figure(), f"Error: Could not retrieve data for '{selected_ticker}'", ""
    
    df, df_future, (mae, rmse) = train_predict_stock_model(df, model_name, predict_days)
    
    # Price Chart
    fig_price = go.Figure(data=[go.Candlestick(
        x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        increasing_line_color='#2ECC71', decreasing_line_color='#E74C3C', name='Price'
    )])
    
    for period in ma_periods:
        fig_price.add_trace(go.Scatter(x=df['Date'], y=df[f'MA_{period}'], mode='lines', name=f'{period}-Day MA',
                                       line=dict(width=1.5, color='#3498DB' if period<100 else '#F1C40F')))
    
    # Predicted Close
    fig_price.add_trace(go.Scatter(x=df['Date'], y=df['Predicted_Close'], mode='lines', name='Predicted Close', line=dict(width=2, color='#FF5733')))
    # Future Predictions
    fig_price.add_trace(go.Scatter(x=df_future['Date'], y=df_future['Predicted_Close'], mode='lines+markers', name=f'Next {predict_days} Days Prediction', line=dict(width=2, dash='dash', color='#FFC300')))
    
    fig_price.update_layout(title=f'{selected_ticker.upper()} Price & Prediction', yaxis_title='Price (INR)', template='plotly_dark', xaxis_rangeslider_visible=False, hovermode='x unified')
    
    # Volume Chart
    fig_volume = go.Figure(data=[go.Bar(x=df['Date'], y=df['Volume'], marker_color='#3498DB')])
    fig_volume.update_layout(title='Trading Volume', yaxis_title='Volume', template='plotly_dark')
    
    metrics_text = f"ML Metrics ({model_name}) → MAE: {mae:.2f} | RMSE: {rmse:.2f}"
    
    return fig_price, fig_volume, error_message, metrics_text


# --- Download CSV ---
@app.callback(
    Output("download-dataframe-csv","data"),
    Input("btn_csv","n_clicks"),
    State('ticker-input','value'),
    State('date-range-picker','start_date'),
    State('date-range-picker','end_date'),
    State('ma-selector','value'),
    State('model-selector','value'),
    State('predict-days-slider','value'),
    prevent_initial_call=True
)
def download_csv(n_clicks, selected_ticker, start_date, end_date, selected_ma_periods, model_name, predict_days):
    ma_periods = sorted([int(p) for p in (selected_ma_periods or [])])
    df = get_and_process_stock_data(selected_ticker, start_date, end_date, ma_periods)
    df, df_future, _ = train_predict_stock_model(df, model_name, predict_days)
    df_combined = pd.concat([df, df_future], ignore_index=True)
    return dcc.send_data_frame(df_combined.to_csv, f"{selected_ticker}_ml_data.csv")


# --- Run App ---
if __name__ == '__main__':
    print("Starting Advanced ML Dash server...")
    app.run(debug=True)



# import pandas as pd
# import yfinance as yf
# import plotly.graph_objects as go
# from dash import Dash, dcc, html
# from dash.dependencies import Input, Output, State
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_absolute_error, mean_squared_error
# import numpy as np

# # --- Configuration ---
# TICKER_DEFAULT = 'RELIANCE.NS'
# START_DATE_DEFAULT = '2020-01-01'
# TODAY = pd.Timestamp.today().strftime('%Y-%m-%d')
# MA_OPTIONS = [
#     {'label': '20-Day MA (Short Term)', 'value': 20},
#     {'label': '50-Day MA (Medium Term)', 'value': 50},
#     {'label': '200-Day MA (Long Term)', 'value': 200}
# ]

# # --- 1. Data Ingestion & Processing Function ---
# def get_and_process_stock_data(ticker, start, end, ma_periods):
#     """Downloads data and calculates moving averages + ML features."""
    
#     if '.' not in ticker.upper() and ticker.isalpha():
#         ticker = ticker.upper() + '.NS'
    
#     try:
#         df = yf.download(ticker, start=start, end=end, progress=False)
#         if df.empty:
#             return pd.DataFrame()
        
#         # Moving Averages
#         for period in ma_periods:
#             df[f'MA_{period}'] = df['Close'].rolling(window=period).mean()
        
#         # --- ML Features ---
#         df['Return'] = (df['Close'] - df['Open']) / df['Open']   # Daily Return
#         df['HL_PCT'] = (df['High'] - df['Low']) / df['Close']    # High-Low %
#         df['Vol_Change'] = df['Volume'].diff().fillna(0)         # Volume change
        
#         return df.reset_index()
#     except Exception as e:
#         print(f"Error downloading data: {e}")
#         return pd.DataFrame()


# # --- 2. ML Model for Prediction ---
# def train_predict_stock_model(df):
#     """Train Linear Regression to predict next day close."""
#     df = df.copy()
#     df['Next_Close'] = df['Close'].shift(-1)  # Target: next day close
#     df = df.dropna()
    
#     # Features for ML
#     features = ['Open', 'High', 'Low', 'Close', 'Volume', 'Return', 'HL_PCT', 'Vol_Change']
#     X = df[features]
#     y = df['Next_Close']
    
#     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
#     model = LinearRegression()
#     model.fit(X_train, y_train)
    
#     # Predict for all data
#     df['Predicted_Close'] = model.predict(X)
    
#     # Compute metrics
#     mae = mean_absolute_error(y_test, model.predict(X_test))
#     rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    
#     return df, (mae, rmse)


# # --- 3. Dashboard ---
# app = Dash(__name__)

# app.layout = html.Div(style={'backgroundColor': '#1E1E1E', 'color': 'white', 'padding': '20px', 'fontFamily': 'Arial, sans-serif'}, children=[
#     html.H1('NSE/BSE Stock Prediction Dashboard', style={'textAlign': 'center', 'color': '#2ECC71', 'marginBottom': '30px'}),
    
#     # Controls
#     html.Div(style={'display': 'flex', 'justifyContent': 'space-around', 'alignItems': 'center',
#                     'marginBottom': '30px', 'padding': '15px', 'border': '1px solid #3A3A3A', 'borderRadius': '8px'}, children=[
#         html.Div(children=[
#             html.Label("Select Stock Ticker:", style={'display': 'block', 'marginBottom': '5px', 'fontWeight': 'bold'}),
#             dcc.Dropdown(
#                 id='ticker-input',
#                 options=[
#                     {'label': 'Reliance Industries (RELIANCE.NS)', 'value': 'RELIANCE.NS'},
#                     {'label': 'TCS (TCS.NS)', 'value': 'TCS.NS'},
#                     {'label': 'Infosys (INFY.NS)', 'value': 'INFY.NS'},
#                     {'label': 'Apple (AAPL)', 'value': 'AAPL'}
#                 ],
#                 value='RELIANCE.NS', style={'color': 'black', 'width': '250px'}
#             )
#         ]),
#         html.Div(children=[
#             html.Label("Date Range:", style={'display': 'block', 'marginBottom': '5px', 'fontWeight': 'bold'}),
#             dcc.DatePickerRange(
#                 id='date-range-picker',
#                 start_date=START_DATE_DEFAULT,
#                 end_date=TODAY,
#                 min_date_allowed='2000-01-01',
#                 max_date_allowed=TODAY,
#                 style={'color': 'black'}
#             )
#         ]),
#         html.Div(children=[
#             html.Label("Select Moving Averages (Days):", style={'display': 'block', 'marginBottom': '5px', 'fontWeight': 'bold'}),
#             dcc.Dropdown(
#                 id='ma-selector',
#                 options=MA_OPTIONS,
#                 value=[20, 50],
#                 multi=True,
#                 style={'color': 'black', 'width': '250px'}
#             )
#         ])
#     ]),
    
#     html.Div(id='error-output', style={'color': '#E74C3C', 'textAlign': 'center', 'marginBottom': '10px', 'fontWeight': 'bold'}),
    
#     dcc.Graph(id='stock-chart', style={'height': '650px', 'border': '1px solid #3A3A3A', 'borderRadius': '8px', 'marginBottom': '20px'}),
#     html.Div(id='ml-metrics', style={'color': '#F1C40F', 'textAlign': 'center', 'marginBottom': '20px', 'fontWeight': 'bold'}),
    
#     html.Div(style={'textAlign': 'center', 'marginTop': '20px'}, children=[
#         html.Button("Download CSV", id="btn_csv", n_clicks=0,
#                     style={'padding': '10px', 'backgroundColor': '#3498DB', 'color': 'white', 'borderRadius': '5px'}),
#         dcc.Download(id="download-dataframe-csv")
#     ]),
    
#     dcc.Graph(id='volume-chart', style={'height': '280px', 'border': '1px solid #3A3A3A', 'borderRadius': '8px'}),
# ])


# # --- 4. Update Graph Callback ---
# @app.callback(
#     [Output('stock-chart', 'figure'),
#      Output('volume-chart', 'figure'),
#      Output('error-output', 'children'),
#      Output('ml-metrics', 'children')],
#     [Input('ticker-input', 'value'),
#      Input('date-range-picker', 'start_date'),
#      Input('date-range-picker', 'end_date'),
#      Input('ma-selector', 'value')]
# )
# def update_graph(selected_ticker, start_date, end_date, selected_ma_periods):
#     error_message = ""
#     ma_periods = sorted([int(p) for p in (selected_ma_periods or [])])
    
#     df = get_and_process_stock_data(selected_ticker, start_date, end_date, ma_periods)
#     if df.empty:
#         return go.Figure(), go.Figure(), f"Error: Could not retrieve data for '{selected_ticker}'", ""
    
#     # Train ML Model
#     df, (mae, rmse) = train_predict_stock_model(df)
    
#     # Price Chart with MA + Predicted
#     fig_price = go.Figure(data=[go.Candlestick(
#         x=df['Date'], open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
#         increasing_line_color='#2ECC71', decreasing_line_color='#E74C3C', name='Price'
#     )])
    
#     for period in ma_periods:
#         fig_price.add_trace(go.Scatter(
#             x=df['Date'], y=df[f'MA_{period}'], mode='lines', name=f'{period}-Day MA',
#             line=dict(width=1.5, color='#3498DB' if period < 100 else '#F1C40F')
#         ))
    
#     # Predicted Close
#     fig_price.add_trace(go.Scatter(
#         x=df['Date'], y=df['Predicted_Close'], mode='lines', name='Predicted Close', line=dict(width=2, color='#FF5733')
#     ))
    
#     fig_price.update_layout(title=f'{selected_ticker.upper()} Price & Prediction', yaxis_title='Price (INR)', template='plotly_dark', xaxis_rangeslider_visible=False, hovermode='x unified')
    
#     # Volume Chart
#     fig_volume = go.Figure(data=[go.Bar(x=df['Date'], y=df['Volume'], marker_color='#3498DB')])
#     fig_volume.update_layout(title='Trading Volume', yaxis_title='Volume', template='plotly_dark')
    
#     metrics_text = f"ML Metrics → MAE: {mae:.2f} | RMSE: {rmse:.2f}"
    
#     return fig_price, fig_volume, error_message, metrics_text


# # --- 5. Download CSV Callback ---
# @app.callback(
#     Output("download-dataframe-csv", "data"),
#     Input("btn_csv", "n_clicks"),
#     State('ticker-input', 'value'),
#     State('date-range-picker', 'start_date'),
#     State('date-range-picker', 'end_date'),
#     State('ma-selector', 'value'),
#     prevent_initial_call=True
# )
# def download_csv(n_clicks, selected_ticker, start_date, end_date, selected_ma_periods):
#     ma_periods = sorted([int(p) for p in (selected_ma_periods or [])])
#     df = get_and_process_stock_data(selected_ticker, start_date, end_date, ma_periods)
#     df, _ = train_predict_stock_model(df)
#     return dcc.send_data_frame(df.to_csv, f"{selected_ticker}_ml_data.csv")


# # --- 6. Run Dashboard ---
# if __name__ == '__main__':
#     print("Starting Dash ML server...")
#     app.run(debug=True)
