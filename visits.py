"""Persistent matching of directed camera reads to vehicle visits."""
import sqlite3
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone

GATE_TIMEZONE = timezone(timedelta(hours=3))
SCHEMA = """
CREATE TABLE IF NOT EXISTS visits (
    id INTEGER PRIMARY KEY,
    plate TEXT NOT NULL,
    entry_capture_id TEXT NOT NULL UNIQUE,
    entry_at INTEGER NOT NULL,
    entry_camera TEXT NOT NULL,
    exit_capture_id TEXT UNIQUE,
    exit_at INTEGER,
    exit_camera TEXT,
    CHECK (exit_at IS NULL OR exit_at >= entry_at)
);
CREATE UNIQUE INDEX IF NOT EXISTS visits_one_open
    ON visits(plate) WHERE exit_at IS NULL;
CREATE INDEX IF NOT EXISTS visits_recent_exit ON visits(exit_at DESC);
CREATE TABLE IF NOT EXISTS visit_reads (
    capture_id TEXT PRIMARY KEY,
    plate TEXT NOT NULL,
    seen_at INTEGER NOT NULL,
    camera TEXT NOT NULL,
    outcome TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visit_reads_outcome_time ON visit_reads(outcome, seen_at DESC);
"""


def plate_key(text):
    return ''.join(unicodedata.normalize('NFC', text).upper().split())


def local_time(epoch):
    return datetime.fromtimestamp(epoch, GATE_TIMEZONE).isoformat() if epoch is not None else None


class VisitStore:
    def __init__(self, path):
        self.path = path

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.executescript(SCHEMA)
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def record(self, capture):
        direction = capture.get('direction')
        if direction not in ('entry', 'exit') or not capture.get('plate_identity'):
            return
        plate = plate_key(capture['plate_identity'])
        if plate in ('', 'UNKNOWN') or not any(char.isalnum() for char in plate):
            return
        captured_at = datetime.strptime(capture['time'], '%Y-%m-%d %H:%M:%S GMT+3')
        seen_at = int(captured_at.replace(tzinfo=GATE_TIMEZONE).timestamp())
        capture_id = capture['id']
        camera = capture['camera_name']
        with closing(self.connect()) as connection, connection:
            # Serialize the lookup and update across all camera threads.
            connection.execute('BEGIN IMMEDIATE')
            if connection.execute('SELECT 1 FROM visit_reads WHERE capture_id = ?', (capture_id,)).fetchone():
                return
            opened = connection.execute(
                'SELECT id, entry_at FROM visits WHERE plate = ? AND exit_at IS NULL', (plate,)
            ).fetchone()
            if direction == 'entry':
                outcome = 'repeat_entry' if opened else 'entry'
                if not opened:
                    connection.execute(
                        'INSERT INTO visits(plate, entry_capture_id, entry_at, entry_camera) VALUES (?, ?, ?, ?)',
                        (plate, capture_id, seen_at, camera),
                    )
            elif opened and opened['entry_at'] <= seen_at:
                connection.execute(
                    'UPDATE visits SET exit_capture_id = ?, exit_at = ?, exit_camera = ? WHERE id = ?',
                    (capture_id, seen_at, camera, opened['id']),
                )
                outcome = 'matched_exit'
            else:
                outcome = 'unmatched_exit'
            connection.execute(
                'INSERT INTO visit_reads(capture_id, plate, seen_at, camera, outcome) VALUES (?, ?, ?, ?, ?)',
                (capture_id, plate, seen_at, camera, outcome),
            )

    def overview(self, limit=100):
        with closing(self.connect()) as connection, connection:
            connection.execute('BEGIN')
            counts = connection.execute(
                'SELECT count(*) FILTER (WHERE exit_at IS NULL) AS open, '
                'count(exit_at) AS matched_exits FROM visits'
            ).fetchone()
            unmatched = connection.execute(
                "SELECT count(*) FROM visit_reads WHERE outcome = 'unmatched_exit'"
            ).fetchone()[0]
            rows = connection.execute(
                'SELECT * FROM visits ORDER BY exit_at IS NULL DESC, coalesce(exit_at, entry_at) DESC, id DESC LIMIT ?',
                (limit,),
            ).fetchall()
            exits = connection.execute(
                "SELECT * FROM visit_reads WHERE outcome = 'unmatched_exit' ORDER BY seen_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        recent = []
        for row in rows:
            visit = dict(row)
            visit['stay_seconds'] = row['exit_at'] - row['entry_at'] if row['exit_at'] is not None else None
            visit['entry_at'] = local_time(row['entry_at'])
            visit['exit_at'] = local_time(row['exit_at'])
            recent.append(visit)
        return {
            **dict(counts), 'unmatched_exits': unmatched, 'visits': recent,
            'recent_unmatched': [{**dict(row), 'seen_at': local_time(row['seen_at'])} for row in exits],
        }
