# Global Financial Dashboard with LSTM Stock Prediction

A Python-based interactive stock market dashboard that provides global financial insights, technical analysis, stock comparisons, and short-term stock price predictions using LSTM.

## Features

- **Global Stock Search:** Search and explore stocks across international markets.
- **Market Overview:** Track global indices and VIX.
- **Interactive Charts:** Visualize historical stock prices using candlestick and volume charts.
- **Technical Indicators:** Analyze stocks using MA20, MA50, MA200, RSI, MACD, and Bollinger Bands.
- **Stock Comparison:** Compare multiple stocks and analyze their correlations.
- **Company Insights:** Explore company information and financial statements.
- **Top Companies:** Discover leading companies based on country.
- **LSTM Price Prediction:** Predict stock prices for the next 3 days using pretrained LSTM models.

## Tech Stack

- **Programming Language:** Python
- **Frontend:** Streamlit, CSS
- **Data Source:** Yahoo Finance (yfinance)
- **Visualization:** Plotly
- **Machine Learning:** TensorFlow, Keras
- **Model:** Long Short-Term Memory (LSTM)
- **Data Processing:** Pandas, NumPy
- **Model Storage:** Joblib

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/sankeerth323/Stocks-dashboard.git
   ```

2. Navigate to the project directory:

   ```bash
   cd Stocks-dashboard
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   streamlit run app.py
   ```

## LSTM Prediction

The dashboard uses pretrained LSTM models to forecast stock prices for the next three days. The models use the previous 60 days of historical stock data as input and generate short-term predictions using stock-specific models and scalers.

## Author

**Sankeerth Reddy**

GitHub: [@sankeerth323](https://github.com/sankeerth323)
