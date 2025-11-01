import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_graphs(user_id=None):
    # Connect to database
    conn = sqlite3.connect(os.path.join("database", "expenses.db"))

    # Fetch expenses for specific user (if logged in)
    if user_id:
        df = pd.read_sql_query("SELECT * FROM expenses WHERE user_id=?", conn, params=(user_id,))
    else:
        df = pd.read_sql_query("SELECT * FROM expenses", conn)

    conn.close()

    # Check if data is empty
    if df.empty:
        print("⚠️ No data found. Add some expenses first.")
        return []

    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Create folder for saving graphs
    os.makedirs("static/graphs", exist_ok=True)

    # -------------------------------
    # 1️⃣ Monthly Expense Trend (Line Chart)
    # -------------------------------
    df['month'] = df['date'].dt.to_period('M')
    monthly_sum = df.groupby('month')['amount'].sum()
    plt.figure(figsize=(8,4))
    monthly_sum.plot(kind='line', marker='o', title='Monthly Expense Trend')
    plt.xlabel('Month')
    plt.ylabel('Total Expense (₹)')
    plt.tight_layout()
    plt.savefig("static/graphs/monthly_trend.png")
    plt.close()

    # -------------------------------
    # 2️⃣ Category-wise Distribution (Pie Chart)
    # -------------------------------
    category_sum = df.groupby('category')['amount'].sum()
    plt.figure(figsize=(6,6))
    category_sum.plot(kind='pie', autopct='%1.1f%%', title='Category-wise Expense Distribution')
    plt.ylabel('')
    plt.tight_layout()
    plt.savefig("static/graphs/category_pie.png")
    plt.close()

    # -------------------------------
    # 3️⃣ Payment Mode Distribution (Bar Chart)
    # -------------------------------
    payment_sum = df.groupby('payment_mode')['amount'].sum()
    plt.figure(figsize=(6,4))
    payment_sum.plot(kind='bar', color='skyblue', title='Payment Mode Distribution')
    plt.ylabel('Total Expense (₹)')
    plt.tight_layout()
    plt.savefig("static/graphs/payment_mode.png")
    plt.close()

    print("✅ Graphs generated in 'static/graphs/' folder.")
    return [
        "graphs/monthly_trend.png",
        "graphs/category_pie.png",
        "graphs/payment_mode.png"
    ]

if __name__ == "__main__":
    generate_graphs()
