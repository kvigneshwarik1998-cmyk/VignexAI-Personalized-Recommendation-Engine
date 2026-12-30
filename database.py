
import psycopg2
import pandas as pd
import os

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5433")),
    "dbname": os.getenv("DB_NAME", "vignexai_db"),
    "user": os.getenv("DB_USER", "vignexai_user"),
    "password": os.getenv("DB_PASSWORD")
}


def get_connection():
    if not DB_CONFIG["password"]:
        raise ValueError(
            "DB_PASSWORD environment variable is not configured."
        )

    return psycopg2.connect(**DB_CONFIG)


def initialize_database():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS items (
            item_id INTEGER PRIMARY KEY,
            item_name TEXT NOT NULL,
            category TEXT,
            description TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interactions (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL,
            item_id INTEGER REFERENCES items(item_id),
            action TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, item_id, action)
        )
    """)

    connection.commit()

    items = pd.read_csv("data/items.csv")
    interactions = pd.read_csv("data/interactions.csv")

    for row in items.itertuples(index=False):
        cursor.execute("""
            INSERT INTO items (item_id, item_name, category, description)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (item_id) DO NOTHING
        """, (
            int(row.item_id),
            row.item_name,
            row.category,
            row.description
        ))

    for row in interactions.itertuples(index=False):
        cursor.execute("""
            INSERT INTO interactions (user_id, item_id, action)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id, item_id, action) DO NOTHING
        """, (
            int(row.user_id),
            int(row.item_id),
            row.action
        ))

    connection.commit()
    cursor.close()
    connection.close()

    print("PostgreSQL database initialized successfully!")
