import sqlite3
import os

# Ensure the folder exists
os.makedirs("database", exist_ok=True)

# Path to the database file
db_path = os.path.join("database", "expenses.db")

# Connect to the database (it will be created if it doesn’t exist)
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Create the expenses table
cursor.execute("""
CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    category TEXT NOT NULL,
    amount REAL NOT NULL,
    payment_mode TEXT,
    notes TEXT
);
""")

# Create the users table (for login system)
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL
);
""")


conn.commit()
conn.close()

print("✅ Database and table created successfully at:", db_path)
import sqlite3

db_path = os.path.join("database", "expenses.db")
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Check existing columns
cursor.execute("PRAGMA table_info(expenses)")
columns = [col[1] for col in cursor.fetchall()]

# Add the user_id column only if it doesn't already exist
if "user_id" not in columns:
    cursor.execute("ALTER TABLE expenses ADD COLUMN user_id INTEGER")
    print("✅ user_id column added to expenses table.")
else:
    print("ℹ️ user_id column already exists, skipping...")

conn.commit()
conn.close()
