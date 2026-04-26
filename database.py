import sqlite3
from datetime import datetime, timedelta

DB_PATH = "medical_data.db"

def create_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_table():
    conn = create_connection()
    c = conn.cursor()

    # Reports table (unchanged)
    c.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        report_type TEXT, diagnosis TEXT, symptoms TEXT,
        treatment TEXT, user_query TEXT, ai_response TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    # Sessions table
    c.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id   INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT DEFAULT 'New Chat',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )""")

    # ── MIGRATION: handle old chat_history that has no session_id ────────────
    c.execute("PRAGMA table_info(chat_history)")
    cols = [row[1] for row in c.fetchall()]

    if not cols:
        # Fresh install – create with session_id from the start
        c.execute("""
        CREATE TABLE chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT, message TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )""")
    elif "session_id" not in cols:
        # Old table exists without session_id → migrate it
        # 1. Create a default session to absorb old messages
        c.execute("INSERT INTO chat_sessions (title) VALUES ('Previous Chat')")
        default_sid = c.lastrowid
        # 2. Rename old table
        c.execute("ALTER TABLE chat_history RENAME TO chat_history_old")
        # 3. Create new table
        c.execute("""
        CREATE TABLE chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT, message TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
        )""")
        # 4. Copy old rows into default session
        c.execute(f"""
        INSERT INTO chat_history (session_id, role, message, timestamp)
        SELECT {default_sid}, role, message, timestamp FROM chat_history_old
        """)
        c.execute("DROP TABLE chat_history_old")

    conn.commit()
    conn.close()


# ── Session helpers ────────────────────────────────────────────────────────────

def create_session(title: str = "New Chat") -> int:
    conn = create_connection()
    c = conn.cursor()
    c.execute("INSERT INTO chat_sessions (title) VALUES (?)", (title,))
    sid = c.lastrowid
    conn.commit()
    conn.close()
    return sid

def rename_session(session_id: int, title: str):
    conn = create_connection()
    conn.execute("UPDATE chat_sessions SET title=? WHERE id=?", (title, session_id))
    conn.commit()
    conn.close()

def delete_session(session_id: int):
    conn = create_connection()
    conn.execute("DELETE FROM chat_history WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM chat_sessions WHERE id=?", (session_id,))
    conn.commit()
    conn.close()

def list_sessions() -> list:
    conn = create_connection()
    c = conn.cursor()
    c.execute("SELECT id, title, created_at FROM chat_sessions ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "created_at": r[2]} for r in rows]

def clear_session_messages(session_id: int):
    conn = create_connection()
    conn.execute("DELETE FROM chat_history WHERE session_id=?", (session_id,))
    conn.commit()
    conn.close()


# ── Message helpers ────────────────────────────────────────────────────────────

def insert_data(report_type, diagnosis, symptoms, treatment, user_query, ai_response):
    conn = create_connection()
    conn.execute("""
    INSERT INTO reports (report_type,diagnosis,symptoms,treatment,user_query,ai_response)
    VALUES (?,?,?,?,?,?)
    """, (report_type, diagnosis, symptoms, treatment, user_query, ai_response))
    conn.commit()
    conn.close()

def insert_chat(session_id: int, role: str, message: str):
    conn = create_connection()
    conn.execute(
        "INSERT INTO chat_history (session_id,role,message) VALUES (?,?,?)",
        (session_id, role, message)
    )
    conn.commit()
    conn.close()

def load_chat(session_id: int) -> list:
    conn = create_connection()
    c = conn.cursor()
    c.execute(
        "SELECT role,message FROM chat_history WHERE session_id=? ORDER BY id ASC",
        (session_id,)
    )
    rows = c.fetchall()
    conn.close()
    return [{"role": "user" if r == "User" else "assistant", "content": m} for r, m in rows]
