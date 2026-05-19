import sqlite3

# Create database
conn = sqlite3.connect("employee_database.db")

cursor = conn.cursor()

# Create table
cursor.execute(
    """
    CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        employee_id TEXT
    )
    """
)

conn.commit()
conn.close()

print("Database Created Successfully!")