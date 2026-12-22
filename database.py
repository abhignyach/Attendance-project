"""SQLite persistence, including encrypted face-template storage."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

from config import DATABASE_PATH


class DuplicateStudentError(ValueError):
    """Raised when a student ID is already registered."""


class BiometricDataError(RuntimeError):
    """Raised when an encrypted face template cannot be read."""


@contextmanager
def connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    path = Path(db_path) if db_path is not None else DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database(db_path: str | Path | None = None) -> None:
    with connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                year INTEGER NOT NULL CHECK (year BETWEEN 1 AND 8),
                registration_date TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS face_embeddings (
                embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                embedding_data BLOB NOT NULL,
                capture_angle TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS attendance (
                attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present' CHECK (status = 'Present'),
                UNIQUE (student_id, attendance_date),
                FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_attendance_date
                ON attendance(attendance_date);
            CREATE INDEX IF NOT EXISTS idx_attendance_student
                ON attendance(student_id);
            """
        )


def _serialize_embedding(embedding: np.ndarray, encryption_key: bytes) -> bytes:
    vector = np.asarray(embedding, dtype="<f4").reshape(-1)
    if vector.size != 128 or not np.isfinite(vector).all():
        raise ValueError("Face embeddings must contain 128 finite values.")
    return Fernet(encryption_key).encrypt(vector.tobytes())


def _deserialize_embedding(encrypted: bytes, encryption_key: bytes) -> np.ndarray:
    try:
        raw = Fernet(encryption_key).decrypt(encrypted)
    except (InvalidToken, ValueError, TypeError) as exc:
        raise BiometricDataError(
            "A stored face template could not be decrypted. Check that the local encryption "
            "key has not changed."
        ) from exc
    vector = np.frombuffer(raw, dtype="<f4").copy()
    if vector.size != 128 or not np.isfinite(vector).all():
        raise BiometricDataError("A stored face template has an invalid format.")
    return vector


def register_student(
    *,
    student_id: str,
    name: str,
    department: str,
    year: int,
    registration_date: date,
    embeddings: Sequence[tuple[np.ndarray, str]],
    encryption_key: bytes,
) -> None:
    if not embeddings:
        raise ValueError("At least one face embedding is required.")
    encrypted_embeddings = [
        (_serialize_embedding(vector, encryption_key), angle) for vector, angle in embeddings
    ]
    try:
        with connection() as conn:
            conn.execute(
                """
                INSERT INTO students (student_id, name, department, year, registration_date)
                VALUES (?, ?, ?, ?, ?)
                """,
                (student_id, name, department, year, registration_date.isoformat()),
            )
            conn.executemany(
                """
                INSERT INTO face_embeddings (student_id, embedding_data, capture_angle)
                VALUES (?, ?, ?)
                """,
                [
                    (student_id, encrypted, angle)
                    for encrypted, angle in encrypted_embeddings
                ],
            )
    except sqlite3.IntegrityError as exc:
        if "students.student_id" in str(exc):
            raise DuplicateStudentError(f"Student ID {student_id} is already registered.") from exc
        raise


def list_students() -> list[dict[str, object]]:
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT s.student_id, s.name, s.department, s.year, s.registration_date,
                   COUNT(f.embedding_id) AS face_samples
            FROM students AS s
            LEFT JOIN face_embeddings AS f ON f.student_id = s.student_id
            GROUP BY s.student_id
            ORDER BY s.name COLLATE NOCASE
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_student(student_id: str) -> dict[str, object] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT student_id, name, department, year, registration_date "
            "FROM students WHERE student_id = ?",
            (student_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def delete_student(student_id: str) -> bool:
    with connection() as conn:
        cursor = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        return cursor.rowcount > 0


def count_students() -> int:
    with connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM students").fetchone()
    return int(row["count"])


def load_face_templates(encryption_key: bytes) -> dict[str, list[np.ndarray]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT student_id, embedding_data FROM face_embeddings ORDER BY embedding_id"
        ).fetchall()
    templates: dict[str, list[np.ndarray]] = {}
    for row in rows:
        templates.setdefault(str(row["student_id"]), []).append(
            _deserialize_embedding(row["embedding_data"], encryption_key)
        )
    return templates


def record_attendance(
    student_id: str, attendance_date: date, attendance_time: str
) -> tuple[dict[str, object], bool]:
    """Insert a daily check-in; return its row and whether it was newly created."""
    with connection() as conn:
        try:
            conn.execute(
                """
                INSERT INTO attendance (student_id, attendance_date, attendance_time, status)
                VALUES (?, ?, ?, 'Present')
                """,
                (student_id, attendance_date.isoformat(), attendance_time),
            )
            newly_recorded = True
        except sqlite3.IntegrityError as exc:
            existing = conn.execute(
                """
                SELECT a.attendance_id, a.student_id, s.name, s.department,
                       a.attendance_date, a.attendance_time, a.status
                FROM attendance AS a
                JOIN students AS s ON s.student_id = a.student_id
                WHERE a.student_id = ? AND a.attendance_date = ?
                """,
                (student_id, attendance_date.isoformat()),
            ).fetchone()
            if existing is None:
                raise exc
            return dict(existing), False

        row = conn.execute(
            """
            SELECT a.attendance_id, a.student_id, s.name, s.department,
                   a.attendance_date, a.attendance_time, a.status
            FROM attendance AS a
            JOIN students AS s ON s.student_id = a.student_id
            WHERE a.student_id = ? AND a.attendance_date = ?
            """,
            (student_id, attendance_date.isoformat()),
        ).fetchone()
    if row is None:
        raise RuntimeError("Attendance was inserted but could not be read back.")
    return dict(row), newly_recorded


def get_attendance_records(
    start_date: date, end_date: date, student_id: str | None = None
) -> list[dict[str, object]]:
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    sql = """
        SELECT a.attendance_id, a.student_id, s.name, s.department, s.year,
               a.attendance_date, a.attendance_time, a.status
        FROM attendance AS a
        JOIN students AS s ON s.student_id = a.student_id
        WHERE a.attendance_date BETWEEN ? AND ?
    """
    parameters: list[object] = [start_date.isoformat(), end_date.isoformat()]
    if student_id:
        sql += " AND a.student_id = ?"
        parameters.append(student_id)
    sql += " ORDER BY a.attendance_date DESC, a.attendance_time DESC, s.name COLLATE NOCASE"
    with connection() as conn:
        rows = conn.execute(sql, parameters).fetchall()
    return [dict(row) for row in rows]
