import sqlite3
import os
import json
from datetime import datetime
from werkzeug.security import generate_password_hash

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'inspections.db')


# ============================================================
# Database Initialization & Migration
# ============================================================

def init_db():
    """
    Initializes the database, creates tables if they do not exist,
    migrates any missing columns safely, and seeds default accounts.
    Existing records and tables are NEVER deleted.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # ---- Users table ----
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            username     TEXT    NOT NULL UNIQUE,
            password_hash TEXT   NOT NULL,
            is_active    INTEGER NOT NULL DEFAULT 1,
            created_at   TEXT    NOT NULL
        )
    ''')

    # ---- Inspections table ----
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS inspections (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp             TEXT    NOT NULL,
            image_name            TEXT    NOT NULL,
            total_persons         INTEGER NOT NULL,
            compliant_workers     INTEGER NOT NULL,
            non_compliant_workers INTEGER NOT NULL,
            compliance_percentage REAL    NOT NULL,
            result_image_path     TEXT    NOT NULL
        )
    ''')

    # ---- Migrate inspections — add any missing columns safely ----
    existing_insp_cols = {row[1] for row in cursor.execute("PRAGMA table_info(inspections)")}

    inspection_migrations = {
        "model_name":              "TEXT    DEFAULT 'unknown'",
        "inference_time_ms":       "REAL    DEFAULT 0.0",
        "total_ppe_detections":    "INTEGER DEFAULT 0",
        "average_safety_score":    "REAL    DEFAULT 0.0",
        "high_risk_workers":       "INTEGER DEFAULT 0",
        "critical_risk_workers":   "INTEGER DEFAULT 0",
        "ambiguous_associations":  "INTEGER DEFAULT 0",
        "inspection_status":       "TEXT    DEFAULT 'COMPLETED'",
        "detailed_results_json":   "TEXT    DEFAULT '[]'",
        "inspection_type":         "TEXT    DEFAULT 'image'",
        "video_filename":          "TEXT    DEFAULT ''",
        "output_video_filename":   "TEXT    DEFAULT ''",
        "total_frames":            "INTEGER DEFAULT 0",
        "processed_frames":        "INTEGER DEFAULT 0",
        "tracked_workers":         "INTEGER DEFAULT 0",
        "video_processing_time_ms":"INTEGER DEFAULT 0",
        "user_id":                 "INTEGER DEFAULT NULL",   # <-- NEW: link to users table
    }

    for col, definition in inspection_migrations.items():
        if col not in existing_insp_cols:
            try:
                cursor.execute(f"ALTER TABLE inspections ADD COLUMN {col} {definition}")
                print(f"[DB] Migrated: added column '{col}' to inspections")
            except sqlite3.OperationalError as e:
                print(f"[DB] Migration skipped for '{col}': {e}")

    conn.commit()

    # ---- Seed default user account if no users exist ----
    count = cursor.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count == 0:
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        default_hash = generate_password_hash("Admin@123")
        cursor.execute(
            "INSERT INTO users (username, password_hash, is_active, created_at) VALUES (?, ?, 1, ?)",
            ("admin", default_hash, now)
        )
        print("[DB] Default user 'admin' created with password 'Admin@123'")
        conn.commit()

    conn.close()


# ============================================================
# User Functions
# ============================================================

def get_user_by_username(username):
    """Returns user dict or None."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ? AND is_active = 1", (username,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id):
    """Returns user dict or None."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ? AND is_active = 1", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


# ============================================================
# Inspection Functions
# ============================================================

def insert_inspection(image_name, total_persons, compliant_workers, non_compliant_workers,
                      compliance_percentage, result_image_path, model_name="unknown",
                      inference_time_ms=0.0, total_ppe_detections=0, average_safety_score=0.0,
                      high_risk_workers=0, critical_risk_workers=0, ambiguous_associations=0,
                      inspection_status="COMPLETED", detailed_results=None,
                      inspection_type="image", video_filename="", output_video_filename="",
                      total_frames=0, processed_frames=0, tracked_workers=0,
                      video_processing_time_ms=0, user_id=None):
    """Inserts a new inspection record. user_id links it to the authenticated user."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    detailed_json = json.dumps(detailed_results) if detailed_results else '[]'

    cursor.execute('''
        INSERT INTO inspections
        (timestamp, image_name, total_persons, compliant_workers, non_compliant_workers,
         compliance_percentage, result_image_path, model_name, inference_time_ms,
         total_ppe_detections, average_safety_score, high_risk_workers, critical_risk_workers,
         ambiguous_associations, inspection_status, detailed_results_json,
         inspection_type, video_filename, output_video_filename, total_frames,
         processed_frames, tracked_workers, video_processing_time_ms, user_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (timestamp, image_name, total_persons, compliant_workers, non_compliant_workers,
          compliance_percentage, result_image_path, model_name, inference_time_ms,
          total_ppe_detections, average_safety_score, high_risk_workers, critical_risk_workers,
          ambiguous_associations, inspection_status, detailed_json,
          inspection_type, video_filename, output_video_filename, total_frames,
          processed_frames, tracked_workers, video_processing_time_ms, user_id))

    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id


def get_all_inspections(user_id=None):
    """
    Fetches inspection records ordered by newest first.
    If user_id is provided, only returns that user's records.
    Old records with NULL user_id are returned regardless (backwards compat).
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    if user_id is not None:
        cursor.execute(
            'SELECT * FROM inspections WHERE user_id = ? OR user_id IS NULL ORDER BY timestamp DESC',
            (user_id,)
        )
    else:
        cursor.execute('SELECT * FROM inspections ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_inspection_by_id(inspection_id, user_id=None):
    """
    Fetches a single inspection by ID.
    If user_id is provided, verifies ownership (NULL user_id = legacy, accessible).
    Returns None if not found or ownership mismatch.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM inspections WHERE id = ?', (inspection_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    d = dict(row)

    # Ownership check: allow access if record has no user_id (legacy) or belongs to this user
    if user_id is not None:
        record_uid = d.get('user_id')
        if record_uid is not None and record_uid != user_id:
            return None  # Belongs to a different user

    # Parse JSON details
    if d.get('detailed_results_json'):
        try:
            d['detailed_results'] = json.loads(d['detailed_results_json'])
        except json.JSONDecodeError:
            d['detailed_results'] = []

    return d


def delete_inspection(inspection_id, user_id=None):
    """
    Deletes an inspection and its associated output files.
    Optionally verifies ownership before deleting.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Optionally verify ownership
    if user_id is not None:
        cursor.execute('SELECT user_id FROM inspections WHERE id = ?', (inspection_id,))
        row = cursor.fetchone()
        if row and row[0] is not None and row[0] != user_id:
            conn.close()
            return False  # Not authorized

    cursor.execute(
        'SELECT result_image_path, inspection_type, output_video_filename FROM inspections WHERE id = ?',
        (inspection_id,)
    )
    row = cursor.fetchone()
    if row:
        result_path, ins_type, vid_path = row
        base = os.path.dirname(os.path.dirname(__file__))

        full_path = os.path.join(base, result_path.lstrip('/').lstrip('\\'))
        if os.path.exists(full_path):
            try:
                os.remove(full_path)
            except Exception:
                pass

        if ins_type == 'video' and vid_path:
            full_vid = os.path.join(base, 'outputs', vid_path)
            if os.path.exists(full_vid):
                try:
                    os.remove(full_vid)
                except Exception:
                    pass

    cursor.execute('DELETE FROM inspections WHERE id = ?', (inspection_id,))
    conn.commit()
    conn.close()
    return True


def get_statistics(user_id=None):
    """Aggregates analytics data. If user_id is set, only that user's data."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    stats = {
        'total_inspections': 0, 'total_persons_checked': 0,
        'avg_compliance_rate': 0.0, 'avg_safety_score': 0.0,
        'high_risk_workers': 0, 'critical_risk_workers': 0,
        'ambiguous_associations': 0, 'recent_trend': [],
    }

    where = ''
    params = []
    if user_id is not None:
        where = 'WHERE (user_id = ? OR user_id IS NULL)'
        params = [user_id]

    try:
        cursor.execute(f'''
            SELECT COUNT(*), SUM(total_persons), AVG(compliance_percentage),
                   AVG(average_safety_score), SUM(high_risk_workers),
                   SUM(critical_risk_workers), SUM(ambiguous_associations)
            FROM inspections {where}
        ''', params)
        row = cursor.fetchone()
        if row and row[0] > 0:
            stats['total_inspections']    = row[0]
            stats['total_persons_checked'] = row[1] or 0
            stats['avg_compliance_rate']   = round(row[2] or 0.0, 1)
            stats['avg_safety_score']      = round(row[3] or 0.0, 1)
            stats['high_risk_workers']     = row[4] or 0
            stats['critical_risk_workers'] = row[5] or 0
            stats['ambiguous_associations']= row[6] or 0
    except sqlite3.OperationalError:
        # Fallback for very old schema
        cursor.execute(f'SELECT COUNT(*), SUM(total_persons), AVG(compliance_percentage) FROM inspections {where}', params)
        row = cursor.fetchone()
        if row and row[0] > 0:
            stats['total_inspections']    = row[0]
            stats['total_persons_checked'] = row[1] or 0
            stats['avg_compliance_rate']   = round(row[2] or 0.0, 1)

    trend_where = where.replace('WHERE', 'WHERE') if where else ''
    cursor.execute(f'''
        SELECT date(timestamp), AVG(compliance_percentage)
        FROM inspections {trend_where}
        GROUP BY date(timestamp)
        ORDER BY date(timestamp) DESC LIMIT 7
    ''', params)
    trend_rows = cursor.fetchall()
    stats['recent_trend'] = [{'date': r[0], 'rate': round(r[1], 1)} for r in reversed(trend_rows)]

    conn.close()
    return stats
