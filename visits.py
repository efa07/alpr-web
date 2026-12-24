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
CREATE INDEX IF NOT EXISTS visit_reads_plate_time ON visit_reads(plate, seen_at);
CREATE TABLE IF NOT EXISTS visit_corrections (
    capture_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS gate_capture_quality (
    capture_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    last_seen INTEGER NOT NULL,
    score REAL NOT NULL
);
"""

GATE_REPEAT_SECONDS = 30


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
        self._record(capture, corrected=False)

    def correct(self, capture):
        self._record(capture, corrected=True)

    def record_gate_capture(self, capture, score, save):
        """Save a confirmed plate once and refresh its photo when a clearer one arrives."""
        self._record(capture, corrected=False, gate=(score, save))

    def _record(self, capture, *, corrected, gate=None):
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
            previous = connection.execute(
                'SELECT reads.plate, photos.score, corrections.capture_id IS NOT NULL AS verified '
                'FROM visit_reads AS reads LEFT JOIN visit_corrections AS corrections USING (capture_id) '
                'LEFT JOIN gate_capture_quality AS photos USING (capture_id) '
                'WHERE reads.capture_id = ?', (capture_id,)
            ).fetchone()
            if previous and (not corrected or (previous['verified'] and previous['plate'] == plate)):
                if (gate and previous['plate'] == plate and not previous['verified']
                        and previous['score'] is not None and gate[0] > previous['score']):
                    score, save = gate
                    save(capture_id)
                    connection.execute('UPDATE gate_capture_quality SET score = ? WHERE capture_id = ?',
                                       (score, capture_id))
                return
            if gate:
                score, save = gate
                camera_id = capture.get('camera_id') or camera
                duplicate = self._recent_gate_capture(connection, plate, camera, camera_id, direction, seen_at)
                if duplicate:
                    canonical = duplicate['capture_id']
                    prior_score = duplicate['score']
                    sharper = prior_score is not None and not duplicate['verified'] and score > prior_score
                    earlier = seen_at < duplicate['seen_at'] and not duplicate['verified']
                    if sharper or earlier:
                        save(canonical, update_photo=sharper, earlier_time=capture['time'] if earlier else None)
                    if sharper:
                        prior_score = score
                    if earlier:
                        connection.execute('UPDATE visit_reads SET seen_at = ? WHERE capture_id = ?', (seen_at, canonical))
                        connection.execute('DELETE FROM visits WHERE plate = ?', (plate,))
                        self._replay(connection, plate)
                    connection.execute(
                        'INSERT INTO gate_capture_quality VALUES (?, ?, ?, ?) '
                        'ON CONFLICT(capture_id) DO UPDATE SET last_seen = MAX(last_seen, excluded.last_seen), score = excluded.score',
                        (canonical, camera_id, max(duplicate['seen_at'], seen_at), prior_score if prior_score is not None else 1.0),
                    )
                    return
            if corrected:
                connection.execute('INSERT OR IGNORE INTO visit_corrections VALUES (?)', (capture_id,))
                outcome = 'entry' if direction == 'entry' else 'unmatched_exit'
                connection.execute(
                    'INSERT INTO visit_reads VALUES (?, ?, ?, ?, ?) '
                    'ON CONFLICT(capture_id) DO UPDATE SET plate = excluded.plate, outcome = excluded.outcome',
                    (capture_id, plate, seen_at, camera, outcome),
                )
                affected = {plate}
                if previous:
                    affected.add(previous['plate'])
                # Remove both histories before replay, since capture IDs are unique across plates.
                connection.executemany('DELETE FROM visits WHERE plate = ?', [(key,) for key in affected])
                for key in sorted(affected):
                    self._replay(connection, key)
                return

            newer = connection.execute(
                'SELECT 1 FROM visit_reads WHERE plate = ? AND (seen_at > ? OR '
                '(seen_at = ? AND ? = \'entry\' AND outcome IN (\'unmatched_exit\', \'matched_exit\'))) LIMIT 1',
                (plate, seen_at, seen_at, direction),
            ).fetchone()
            if newer:
                outcome = 'entry' if direction == 'entry' else 'unmatched_exit'
            else:
                outcome = self._match(connection, plate, direction, capture_id, seen_at, camera)
            connection.execute(
                'INSERT INTO visit_reads(capture_id, plate, seen_at, camera, outcome) VALUES (?, ?, ?, ?, ?)',
                (capture_id, plate, seen_at, camera, outcome),
            )
            if newer:
                connection.execute('DELETE FROM visits WHERE plate = ?', (plate,))
                self._replay(connection, plate)
            if gate:
                connection.execute('INSERT INTO gate_capture_quality VALUES (?, ?, ?, ?)',
                                   (capture_id, camera_id, seen_at, score))
                save(capture_id)

    @staticmethod
    def _recent_gate_capture(connection, plate, camera, camera_id, direction, seen_at):
        return connection.execute(
            """SELECT reads.capture_id, reads.seen_at, photos.score, corrections.capture_id IS NOT NULL AS verified
               FROM visit_reads AS reads
               LEFT JOIN gate_capture_quality AS photos USING (capture_id)
               LEFT JOIN visit_corrections AS corrections USING (capture_id)
               WHERE reads.plate = :plate
                 AND (photos.camera_id = :camera_id OR (photos.camera_id IS NULL AND reads.camera = :camera))
                 AND (reads.outcome IN ('entry', 'repeat_entry')) = :entry
                 AND reads.seen_at <= :latest AND COALESCE(photos.last_seen, reads.seen_at) >= :earliest
                 AND NOT EXISTS (
                     SELECT 1 FROM visit_reads AS other
                     WHERE other.plate = reads.plate
                       AND (other.outcome IN ('entry', 'repeat_entry')) <> :entry
                       AND other.seen_at BETWEEN MIN(reads.seen_at, :seen) AND MAX(reads.seen_at, :seen)
                 )
               ORDER BY reads.seen_at, reads.rowid LIMIT 1""",
            {'plate': plate, 'camera': camera, 'camera_id': camera_id, 'entry': direction == 'entry', 'seen': seen_at,
             'latest': seen_at + GATE_REPEAT_SECONDS, 'earliest': seen_at - GATE_REPEAT_SECONDS},
        ).fetchone()

    @staticmethod
    def _match(connection, plate, direction, capture_id, seen_at, camera):
        opened = connection.execute(
            'SELECT id, entry_at FROM visits WHERE plate = ? AND exit_at IS NULL', (plate,)
        ).fetchone()
        if direction == 'entry':
            if opened:
                return 'repeat_entry'
            connection.execute(
                'INSERT INTO visits(plate, entry_capture_id, entry_at, entry_camera) VALUES (?, ?, ?, ?)',
                (plate, capture_id, seen_at, camera),
            )
            return 'entry'
        if opened and opened['entry_at'] <= seen_at:
            connection.execute(
                'UPDATE visits SET exit_capture_id = ?, exit_at = ?, exit_camera = ? WHERE id = ?',
                (capture_id, seen_at, camera, opened['id']),
            )
            return 'matched_exit'
        return 'unmatched_exit'

    def _replay(self, connection, plate):
        reads = connection.execute(
            "SELECT *, outcome IN ('entry', 'repeat_entry') AS is_entry FROM visit_reads WHERE plate = ? "
            "ORDER BY seen_at, is_entry DESC, rowid",
            (plate,),
        ).fetchall()
        for read in reads:
            direction = 'entry' if read['is_entry'] else 'exit'
            outcome = self._match(connection, plate, direction, read['capture_id'], read['seen_at'], read['camera'])
            connection.execute('UPDATE visit_reads SET outcome = ? WHERE capture_id = ?', (outcome, read['capture_id']))

    def capture_details(self, capture_ids):
        if not capture_ids:
            return {}
        placeholders = ', '.join('?' for _ in capture_ids)
        with closing(self.connect()) as connection:
            rows = connection.execute(
                'SELECT reads.capture_id, reads.seen_at, reads.plate, '
                'CASE WHEN corrections.capture_id IS NOT NULL THEN reads.plate END AS verified_plate, '
                'visits.exit_at - visits.entry_at AS stay_seconds, photos.score AS photo_revision FROM visit_reads AS reads '
                'LEFT JOIN visits ON visits.exit_capture_id = reads.capture_id '
                'LEFT JOIN visit_corrections AS corrections ON corrections.capture_id = reads.capture_id '
                'LEFT JOIN gate_capture_quality AS photos ON photos.capture_id = reads.capture_id '
                f'WHERE reads.capture_id IN ({placeholders})',
                capture_ids,
            )
            return {row['capture_id']: dict(row) for row in rows}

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
