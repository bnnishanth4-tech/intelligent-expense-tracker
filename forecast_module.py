import sqlite3
import pandas as pd
import os
from sklearn.linear_model import LinearRegression
import numpy as np

def forecast_expense(user_id=None):
    """
    Predicts next month's total expense for a given user (if user_id is provided).
    Uses a simple linear regression model on past monthly totals.
    """
    conn = sqlite3.connect(os.path.join("database", "expenses.db"))

    # Filter by user_id if available
    if user_id:
        df = pd.read_sql_query("SELECT * FROM expenses WHERE user_id=?", conn, params=(user_id,))
    else:
        df = pd.read_sql_query("SELECT * FROM expenses", conn)

    conn.close()

    # If no data, return 0
    if df.empty:
        print("⚠️ No data to forecast.")
        return 0

    # Prepare data
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['month'] = df['date'].dt.to_period('M')
    monthly_expense = df.groupby('month')['amount'].sum().reset_index()

    # Create numeric month index
    monthly_expense['month_num'] = np.arange(len(monthly_expense))

    # If not enough data, return last month's expense
    if len(monthly_expense) < 2:
        return monthly_expense['amount'].iloc[-1]

    # Train linear regression model
    X = monthly_expense[['month_num']]
    y = monthly_expense['amount']
    model = LinearRegression()
    model.fit(X, y)

    # Predict next month's expense
    next_month = np.array([[len(monthly_expense)]])
    predicted = model.predict(next_month)[0]
    return float(predicted)
