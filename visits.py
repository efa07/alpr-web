"""Persistent matching of directed camera reads to vehicle visits."""
import json
import re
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


def exit_similarity(observed, parked):
    a = re.fullmatch(r'([A-Z]*)([0-9]{4,})', observed)
    b = re.fullmatch(r'([A-Z]*)([0-9]{4,})', parked)
    if not a or not b:
        return 0
    prefix, digits = a.groups()
    other_prefix, other_digits = b.groups()
    if digits == other_digits:
        return 2
    if prefix != other_prefix or abs(len(digits) - len(other_digits)) != 1:
        return 0
    short, long = sorted((digits, other_digits), key=len)
    return int(any(long[:i] + long[i + 1:] == short for i in range(len(long))))


def plate_key(text):
    return ''.join(unicodedata.normalize('NFC', text).upper().split())


def local_time(epoch):
    return datetime.fromtimestamp(epoch, GATE_TIMEZONE).isoformat() if epoch is not None else None


class VisitStore:
    def __init__(self, path, capture_root=None):
        self.path = path
        self.capture_root = capture_root

    @classmethod
    def for_captures(cls, root):
        private_dir = root.with_name(root.name + '-data')
        return cls(private_dir / 'local-visits.sqlite3', root)

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute('PRAGMA foreign_keys = ON')
            if connection.execute('PRAGMA user_version').fetchone()[0] == 0:
                connection.executescript(SCHEMA)
                with connection:
                    connection.execute('BEGIN IMMEDIATE')
                    if connection.execute('PRAGMA user_version').fetchone()[0] == 0:
                        self._migrate(connection)
        except Exception:
            connection.close()
            raise
        return connection

    def _migrate(self, db):
        for table in ('entrance', 'exit'):
            db.execute(f'CREATE TABLE {table} (capture_id TEXT PRIMARY KEY REFERENCES visit_reads(capture_id) '
                       'ON DELETE CASCADE, metadata TEXT NOT NULL)')
        db.execute('CREATE TABLE other_captures (capture_id TEXT PRIMARY KEY, captured_at TEXT NOT NULL, metadata TEXT NOT NULL)')
        db.execute('CREATE INDEX other_captures_time ON other_captures(captured_at DESC)')
        db.execute('CREATE INDEX visit_reads_time ON visit_reads(seen_at DESC)')
        for row in db.execute('SELECT r.*, q.camera_id FROM visit_reads r LEFT JOIN gate_capture_quality q USING(capture_id)'):
            table = 'entrance' if row['outcome'] in ('entry', 'repeat_entry') else 'exit'
            capture_id = row['capture_id']
            metadata = {'camera_id': row['camera_id'] or row['camera'], 'image_file': capture_id + '-plate.jpg'}
            db.execute(f'INSERT INTO {table} VALUES (?, ?)', (capture_id, json.dumps(metadata)))
        if self.capture_root:
            for path in (self.capture_root / 'events').glob('*.json'):
                self._import_capture(db, path.read_text())
            history = self.capture_root / 'captures.jsonl'
            if history.exists():
                with history.open() as stream:
                    for line in stream:
                        self._import_capture(db, line)
        self._replay(db)
        db.execute('PRAGMA user_version = 1')

    def _import_capture(self, db, raw):
        from anpr.integration import read_metadata

        try:
            row = read_metadata(json.loads(raw), self.capture_root)
            if row.get('direction') in ('entry', 'exit'):
                table = 'entrance' if row['direction'] == 'entry' else 'exit'
                db.execute(f'UPDATE {table} SET metadata=? WHERE capture_id=?',
                           (self._metadata(row), row['id']))
            elif row.get('trigger') != 'event' or row.get('image_file'):
                self._save_other(db, row)
        except (ValueError, KeyError, AttributeError):
            # Historical event files and JSONL can contain incomplete records.
            return

    @staticmethod
    def _metadata(row):
        return json.dumps({k: row[k] for k in ('camera_id', 'lane', 'image_file', 'local_recognition') if k in row})

    @staticmethod
    def _save_other(db, row):
        db.execute('INSERT INTO other_captures VALUES (?, ?, ?) ON CONFLICT(capture_id) '
                   'DO UPDATE SET metadata=excluded.metadata', (row['id'], row['time'], json.dumps(row)))

    def save_other(self, row):
        with closing(self.connect()) as db, db:
            self._save_other(db, row)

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
            table = 'entrance' if direction == 'entry' else 'exit'
            if previous and (not corrected or (previous['verified'] and previous['plate'] == plate)):
                if (gate and previous['plate'] == plate and not previous['verified']
                        and previous['score'] is not None and gate[0] > previous['score']):
                    score, save = gate
                    save(capture_id)
                    connection.execute(f'UPDATE {table} SET metadata=? WHERE capture_id=?', (self._metadata(capture), capture_id))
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
                        metadata = self._metadata({**capture, 'image_file': canonical + '-plate.jpg'})
                        connection.execute(f'UPDATE {table} SET metadata=? WHERE capture_id=?', (metadata, canonical))
                    if earlier:
                        connection.execute('UPDATE visit_reads SET seen_at = ? WHERE capture_id = ?', (seen_at, canonical))
                        self._replay(connection)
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
                connection.execute(f'INSERT OR IGNORE INTO {table} VALUES (?, ?)', (capture_id, self._metadata(capture)))
                self._replay(connection)
                return

            newer = connection.execute(
                "SELECT 1 FROM visit_reads WHERE seen_at > ? OR (seen_at = ? AND ? = 'entry' "
                "AND outcome IN ('matched_exit','unmatched_exit')) LIMIT 1", (seen_at, seen_at, direction),
            ).fetchone()
            if newer:
                outcome = 'entry' if direction == 'entry' else 'unmatched_exit'
            else:
                outcome = self._match(connection, plate, direction, capture_id, seen_at, camera)
            connection.execute('INSERT INTO visit_reads VALUES (?, ?, ?, ?, ?)', (capture_id, plate, seen_at, camera, outcome))
            connection.execute(f'INSERT INTO {table} VALUES (?, ?)', (capture_id, self._metadata(capture)))
            if newer:
                self._replay(connection)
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
                     LEFT JOIN visits AS completed ON completed.exit_capture_id = other.capture_id
                     WHERE (other.plate = reads.plate OR completed.plate = reads.plate
                            OR EXISTS (SELECT 1 FROM visits v WHERE v.exit_capture_id = reads.capture_id
                                       AND v.plate = other.plate))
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
        if not opened:
            best_score = 0
            # A repeated departure must not close a second, similarly numbered car
            # that was already parked when the same exit serial last matched.
            candidates = connection.execute("""
                SELECT id, plate, entry_at FROM visits
                WHERE exit_at IS NULL AND entry_at <= ? AND entry_at > coalesce((
                    SELECT max(r.seen_at) FROM visit_reads r JOIN visits v ON v.exit_capture_id = r.capture_id
                    WHERE r.plate = ? AND r.seen_at <= ?
                ), -1)""", (seen_at, plate, seen_at))
            for candidate in candidates:
                score = exit_similarity(plate, candidate['plate'])
                if score > best_score:
                    best_score, opened = score, candidate
                elif score == best_score:
                    opened = None
        if opened and opened['entry_at'] <= seen_at:
            connection.execute(
                'UPDATE visits SET exit_capture_id = ?, exit_at = ?, exit_camera = ? WHERE id = ?',
                (capture_id, seen_at, camera, opened['id']),
            )
            return 'matched_exit'
        return 'unmatched_exit'

    def _replay(self, connection):
        connection.execute('DELETE FROM visits')
        reads = connection.execute(
            "SELECT *, outcome IN ('entry', 'repeat_entry') AS is_entry FROM visit_reads "
            "ORDER BY seen_at, is_entry DESC, rowid",
        ).fetchall()
        for read in reads:
            direction = 'entry' if read['is_entry'] else 'exit'
            outcome = self._match(connection, read['plate'], direction, read['capture_id'], read['seen_at'], read['camera'])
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

    def activity(self, limit=100):
        with closing(self.connect()) as db, db:
            db.execute('BEGIN')
            items = [json.loads(r[0]) for r in db.execute(
                'SELECT metadata FROM other_captures ORDER BY captured_at DESC LIMIT ?', (limit,))]
            rows = db.execute("""
                SELECT r.*, e.capture_id IS NOT NULL AS entering, coalesce(e.metadata,x.metadata) AS metadata,
                       v.plate AS parked_plate, v.exit_at-v.entry_at AS duration,
                       c.capture_id IS NOT NULL AS verified, q.score
                FROM visit_reads r LEFT JOIN entrance e USING(capture_id) LEFT JOIN exit x USING(capture_id)
                LEFT JOIN visits v ON v.exit_capture_id=r.capture_id
                LEFT JOIN visit_corrections c USING(capture_id) LEFT JOIN gate_capture_quality q USING(capture_id)
                ORDER BY r.seen_at DESC, r.rowid DESC LIMIT ?""", (limit,))
            for row in rows:
                item = json.loads(row['metadata'])
                item.update(id=row['capture_id'], plate=row['plate'], camera_name=row['camera'], trigger='event',
                            time=datetime.fromtimestamp(row['seen_at'], GATE_TIMEZONE).strftime('%Y-%m-%d %H:%M:%S GMT+3'),
                            direction='entry' if row['entering'] else 'exit', visit_match_eligible=True,
                            recognition='operator_verified' if row['verified'] else 'local_ocr')
                if row['duration'] is not None:
                    item.update(stay_seconds=row['duration'], matched_plate=row['parked_plate'])
                if row['score'] is not None:
                    item['photo_revision'] = row['score']
                items.append(item)
        return sorted(items, key=lambda item: item['time'], reverse=True)[:limit]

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
