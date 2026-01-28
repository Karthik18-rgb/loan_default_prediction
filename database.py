import sqlite3

DB_NAME = "loan_predictions.db"
def get_connection():
    return sqlite3.connect(DB_NAME)

def create_table():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
                   CREATE TABLE IF NOT EXISTS predictions
                   (id INTEGER PRIMARY KEY AUTOINCREMENT,
                   age INTEGER,
                   annual_income REAL,
                   credit_score INTEGER,
                   loan_amount REAL,
                   loan_term INTEGER,
                   delinquency_history INTEGER,
                   prediction INTEGER,
                   probability REAL,
                   timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                   )
                   """)
    conn.commit()
    conn.close

def insert_prediction(data, prediction, probability):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""INSERT INTO predictions (age, annual_income, credit_score,
                   loan_amount, loan_term, delinquency_history, 
                   prediction, probability)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",(
                       data["age"],
                       data["annual_income"],
                       data["credit_score"],
                       data["loan_amount"],
                       data["loan_term"],
                       data["delinquency_history"],
                       prediction,
                       probability
                   ))
    conn.commit()
    conn.close

def fetch_all_predictions():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows