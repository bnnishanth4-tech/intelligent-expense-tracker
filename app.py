from flask import Flask, render_template, request, redirect, send_file
import sqlite3
import os
import io
from datetime import datetime, timedelta
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from flask_login import (
    LoginManager, UserMixin,
    login_user, logout_user, login_required, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash
from ml_module import train_and_predict, detect_anomalies, generate_recommendations
from nlp_module import predict_category  # 🧠 NLP auto-categorization


# -------------------------------
# App Setup
# -------------------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

DB_PATH = os.path.join("database", "expenses.db")


# -------------------------------
# User Model
# -------------------------------
class User(UserMixin):
    def __init__(self, id, username, password):
        self.id = id
        self.username = username
        self.password = password


@login_manager.user_loader
def load_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE id=?", (user_id,))
    row = cur.fetchone()
    conn.close()
    if row:
        return User(row[0], row[1], row[2])
    return None


# -------------------------------
# Registration
# -------------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = generate_password_hash(request.form['password'])

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        try:
            cur.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            conn.close()
            return redirect('/login')
        except:
            conn.close()
            return "⚠️ Username already exists."

    return render_template('register.html')


# -------------------------------
# Login
# -------------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username=?", (username,))
        row = cur.fetchone()
        conn.close()

        if row and check_password_hash(row[2], password):
            user = User(row[0], row[1], row[2])
            login_user(user)
            return redirect('/')
        else:
            return "❌ Invalid credentials."

    return render_template('login.html')


# -------------------------------
# Logout
# -------------------------------
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect('/login')


# -------------------------------
# 1️⃣ Home Page - User-specific Expenses
# -------------------------------
@app.route('/')
@login_required
def index():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT * FROM expenses WHERE user_id=? ORDER BY date DESC", (current_user.id,))
    data = cur.fetchall()
    conn.close()
    return render_template('index.html', expenses=data)


# -------------------------------
# 2️⃣ Add Expense
# -------------------------------
@app.route('/add', methods=['POST'])
@login_required
def add_expense():
    date = request.form['date']
    category = request.form['category'].strip()
    amount = float(request.form['amount'])
    payment_mode = request.form['payment_mode']
    notes = request.form['notes'].strip()

    if not category:
        category = predict_category(notes)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO expenses (date, category, amount, payment_mode, notes, user_id)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (date, category, amount, payment_mode, notes, current_user.id))
    conn.commit()
    conn.close()

    return redirect('/')


# -------------------------------
# 3️⃣ Analytics (User-specific)
# -------------------------------
@app.route('/analytics')
@login_required
def analytics():
    from analytics_module import generate_graphs
    generate_graphs(current_user.id)  # optional: modify function to accept user_id
    graphs = [
        'graphs/monthly_trend.png',
        'graphs/category_pie.png',
        'graphs/payment_mode.png'
    ]
    return render_template('analytics.html', graphs=graphs)


# -------------------------------
# 4️⃣ Smart Insights (User-specific)
# -------------------------------
@app.route("/smart_insights")
@login_required
def smart_insights():
    from forecast_module import forecast_expense
    predicted = forecast_expense(current_user.id)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM expenses WHERE user_id=?", conn, params=(current_user.id,))
    conn.close()

    df['date'] = pd.to_datetime(df['date'])
    monthly_expense = df.groupby(df['date'].dt.to_period('M'))['amount'].sum().reset_index()
    monthly_expense['date'] = monthly_expense['date'].dt.to_timestamp()

    labels = monthly_expense['date'].dt.strftime('%b %Y').tolist()
    values = monthly_expense['amount'].tolist()

    next_month_label = (monthly_expense['date'].max() + pd.DateOffset(months=1)).strftime('%b %Y')
    labels.append(next_month_label)
    values.append(round(predicted, 2))

    df['z_score'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
    anomalies = df[df['z_score'].abs() > 2]
    anomaly_count = len(anomalies)

    monthly_avg = df['amount'].mean()
    tips = generate_recommendations(predicted, monthly_avg, anomaly_count)

    return render_template(
        "smart_insights.html",
        predicted=predicted,
        anomalies=anomalies.to_dict(orient="records"),
        labels=labels,
        values=values,
        tips=tips
    )


# -------------------------------
# 5️⃣ Download Report (User-specific)
# -------------------------------
@app.route("/download_report")
@login_required
def download_report():
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(120, height - 60, "Intelligent Expense Tracker Report")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 90, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    from forecast_module import forecast_expense
    predicted = forecast_expense(current_user.id)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM expenses WHERE user_id=?", conn, params=(current_user.id,))
    conn.close()

    df['date'] = pd.to_datetime(df['date'])
    monthly_expense = df.groupby(df['date'].dt.to_period('M'))['amount'].sum().reset_index()
    monthly_expense['date'] = monthly_expense['date'].dt.to_timestamp()

    labels = monthly_expense['date'].dt.strftime('%b %Y').tolist()
    values = monthly_expense['amount'].tolist()
    next_month_label = (monthly_expense['date'].max() + pd.DateOffset(months=1)).strftime('%b %Y')
    labels.append(next_month_label)
    values.append(predicted)

    plt.figure(figsize=(6, 3))
    plt.plot(labels, values, marker='o', linestyle='-', color='teal')
    plt.title('Monthly Expense Trend + Prediction')
    plt.xlabel('Month')
    plt.ylabel('Total Expense (₹)')
    plt.xticks(rotation=45)
    plt.tight_layout()

    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png')
    img_buffer.seek(0)
    c.drawImage(ImageReader(img_buffer), 50, height - 400, width=500, height=200)
    plt.close()

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 430, "Predicted Next Month's Total Expense:")
    c.setFont("Helvetica", 12)
    c.drawString(70, height - 450, f"₹{predicted:.2f}")

    df['z_score'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
    anomalies = df[df['z_score'].abs() > 2]
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 480, "Detected Anomalies:")

    if anomalies.empty:
        c.drawString(70, height - 500, "✅ No unusual expenses detected.")
    else:
        y = height - 500
        for _, row in anomalies.iterrows():
            if y < 100:
                c.showPage()
                y = height - 50
            c.drawString(70, y, f"{row['date']} - {row['category']} - ₹{row['amount']}")
            y -= 20

    c.showPage()
    c.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="Smart_Insights_Report.pdf", mimetype="application/pdf")


# -------------------------------
# 6️⃣ Chatbot (User-specific)
# -------------------------------
@app.route('/chatbot', methods=['POST'])
@login_required
def chatbot():
    import re
    user_input = request.json.get("message", "").lower()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    response = "Sorry, I didn’t understand that question."

    today = datetime.now()
    start_of_week = today - timedelta(days=today.weekday())
    start_of_month = today.replace(day=1)

    # Filter by current_user.id in every query
    if "food" in user_input and "month" in user_input:
        cur.execute("SELECT SUM(amount) FROM expenses WHERE user_id=? AND category LIKE '%food%' AND date>=?",
                    (current_user.id, start_of_month.strftime('%Y-%m-%d')))
        total = cur.fetchone()[0] or 0
        response = f"You spent ₹{total:.2f} on food this month."

    elif "week" in user_input:
        cur.execute("SELECT SUM(amount) FROM expenses WHERE user_id=? AND date>=?",
                    (current_user.id, start_of_week.strftime('%Y-%m-%d')))
        total = cur.fetchone()[0] or 0
        response = f"You spent ₹{total:.2f} this week."

    elif "month" in user_input:
        cur.execute("SELECT SUM(amount) FROM expenses WHERE user_id=? AND date>=?",
                    (current_user.id, start_of_month.strftime('%Y-%m-%d')))
        total = cur.fetchone()[0] or 0
        response = f"Your total expenses this month are ₹{total:.2f}."

    elif "highest" in user_input or "most" in user_input:
        cur.execute("SELECT category, SUM(amount) FROM expenses WHERE user_id=? GROUP BY category ORDER BY SUM(amount) DESC LIMIT 1",
                    (current_user.id,))
        row = cur.fetchone()
        if row:
            response = f"Your highest spending category is {row[0]} with ₹{row[1]:.2f}."

    elif "how many" in user_input or "count" in user_input:
        cur.execute("SELECT COUNT(*) FROM expenses WHERE user_id=?", (current_user.id,))
        count = cur.fetchone()[0]
        response = f"You’ve recorded {count} expenses so far."

    conn.close()
    return {"response": response}


# -------------------------------
# Run the Flask App
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)
