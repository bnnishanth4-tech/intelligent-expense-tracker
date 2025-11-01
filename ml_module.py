import pandas as pd
import sqlite3
from sklearn.linear_model import LinearRegression
import numpy as np

def train_and_predict():
    # Connect to database
    conn = sqlite3.connect("database/expenses.db")
    df = pd.read_sql_query("SELECT * FROM expenses", conn)
    conn.close()

    # Ensure date column is in datetime format
    df['date'] = pd.to_datetime(df['date'])

    # Aggregate total expenses by month
    monthly_expense = df.groupby(df['date'].dt.to_period('M'))['amount'].sum().reset_index()
    monthly_expense['date'] = monthly_expense['date'].dt.to_timestamp()

    # Create features
    monthly_expense['month_num'] = monthly_expense['date'].dt.month
    X = monthly_expense[['month_num']]
    y = monthly_expense['amount']

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # Predict next month’s expense
    next_month = np.array([[monthly_expense['month_num'].max() + 1 if monthly_expense['month_num'].max() < 12 else 1]])
    predicted = model.predict(next_month)[0]

    print(f"📈 Predicted next month's total expense: ₹{predicted:.2f}")
    return predicted

def detect_anomalies():
    conn = sqlite3.connect("database/expenses.db")
    df = pd.read_sql_query("SELECT * FROM expenses", conn)
    conn.close()

    # Compute z-score for each expense
    df['z_score'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()

    # Flag anomalies
    anomalies = df[df['z_score'].abs() > 2]
    if not anomalies.empty:
        print("\n⚠️ Detected unusual expenses:")
        print(anomalies[['date', 'category', 'amount']])
    else:
        print("\n✅ No anomalies detected.")

def generate_recommendations(predicted_expense, monthly_avg, anomaly_count):
    tips = []

    # 1️⃣ Compare prediction with average
    if predicted_expense > monthly_avg * 1.2:
        tips.append("⚠️ Your predicted expenses are significantly higher than average. Consider setting a monthly budget limit.")
    elif predicted_expense < monthly_avg * 0.8:
        tips.append("✅ Great job! Your expenses are below average. Try investing the savings in a recurring deposit or mutual fund.")
    else:
        tips.append("💰 Your spending is stable. Keep tracking your daily expenses to maintain this trend.")

    # 2️⃣ Check for anomalies
    if anomaly_count > 0:
        tips.append(f"🚨 {anomaly_count} unusual expenses detected. Review them to avoid overspending next month.")

    # 3️⃣ Add general advice based on thresholds
    if predicted_expense > 30000:
        tips.append("📉 Try to cut down on luxury or non-essential items this month.")
    elif predicted_expense < 10000:
        tips.append("💡 You might have room to save or invest more aggressively.")

    if not tips:
        tips.append("✅ Finances look healthy. Keep monitoring regularly.")

    return tips



if __name__ == "__main__":
    train_and_predict()
    detect_anomalies()
