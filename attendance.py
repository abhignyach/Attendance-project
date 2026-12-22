"""Attendance recording, filtering, CSV exports, and summaries."""

from __future__ import annotations

from datetime import date, datetime
from io import StringIO

import pandas as pd

from database import (
    count_students,
    get_attendance_records,
    get_student,
    list_students,
    record_attendance,
)

ATTENDANCE_COLUMNS = [
    "student_id",
    "name",
    "department",
    "year",
    "attendance_date",
    "attendance_time",
    "status",
]


def mark_attendance(
    student_id: str, at: datetime | None = None
) -> tuple[dict[str, object], bool]:
    timestamp = at or datetime.now()
    normalized_id = student_id.strip().upper()
    student = get_student(normalized_id)
    if student is None:
        raise ValueError(f"Student ID {normalized_id} is not registered.")
    return record_attendance(
        normalized_id, timestamp.date(), timestamp.time().replace(microsecond=0).isoformat()
    )


def attendance_frame(
    start_date: date, end_date: date, student_id: str | None = None
) -> pd.DataFrame:
    records = get_attendance_records(start_date, end_date, student_id)
    return pd.DataFrame.from_records(records, columns=["attendance_id", *ATTENDANCE_COLUMNS])


def attendance_csv(
    start_date: date, end_date: date, student_id: str | None = None
) -> bytes:
    frame = attendance_frame(start_date, end_date, student_id)
    output = StringIO()
    frame[ATTENDANCE_COLUMNS].to_csv(output, index=False)
    return output.getvalue().encode("utf-8-sig")


def daily_summary(start_date: date, end_date: date) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    records = get_attendance_records(start_date, end_date)
    total_students = count_students()
    counts = pd.Series(
        [str(record["attendance_date"]) for record in records], dtype="string"
    ).value_counts()
    days = pd.date_range(start_date, end_date, freq="D")
    rows = []
    for day in days:
        day_key = day.date().isoformat()
        present = int(counts.get(day_key, 0))
        percentage = (present / total_students * 100.0) if total_students else 0.0
        rows.append(
            {
                "date": day_key,
                "present": present,
                "absent": max(total_students - present, 0),
                "total_students": total_students,
                "attendance_percent": round(percentage, 2),
            }
        )
    return pd.DataFrame(rows)


def monthly_summary(start_date: date, end_date: date) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    daily = daily_summary(start_date, end_date)
    if daily.empty:
        return pd.DataFrame(
            columns=["month", "present_marks", "possible_marks", "attendance_percent"]
        )
    daily["month"] = daily["date"].str.slice(0, 7)
    total_students = count_students()
    result = (
        daily.groupby("month", as_index=False)
        .agg(days_in_period=("date", "count"), present_marks=("present", "sum"))
    )
    result["possible_marks"] = result["days_in_period"] * total_students
    result["attendance_percent"] = result.apply(
        lambda row: round(
            (row["present_marks"] / row["possible_marks"] * 100.0)
            if row["possible_marks"]
            else 0.0,
            2,
        ),
        axis=1,
    )
    return result[["month", "present_marks", "possible_marks", "attendance_percent"]]


def student_attendance_summary(start_date: date, end_date: date) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError("Start date must be on or before end date.")
    records = get_attendance_records(start_date, end_date)
    students = pd.DataFrame.from_records(
        list_students(), columns=["student_id", "name", "department"]
    )
    if students.empty:
        students["days_present"] = pd.Series(dtype="int64")
        students["attendance_percent"] = pd.Series(dtype="float64")
        return students
    present_counts = pd.Series(
        [str(record["student_id"]) for record in records], dtype="string"
    ).value_counts()
    days_in_period = (end_date - start_date).days + 1
    students["days_present"] = students["student_id"].map(present_counts).fillna(0).astype(int)
    students["attendance_percent"] = (
        students["days_present"].div(days_in_period).mul(100).round(2)
    )
    return students


def recent_attendance(on_date: date | None = None, limit: int = 8) -> pd.DataFrame:
    target_date = on_date or date.today()
    frame = attendance_frame(target_date, target_date)
    return frame.head(limit)


def today_summary(on_date: date | None = None) -> dict[str, int | float]:
    target_date = on_date or date.today()
    present = len(get_attendance_records(target_date, target_date))
    total = count_students()
    return {
        "total": total,
        "present": present,
        "absent": max(total - present, 0),
        "percentage": round((present / total * 100.0) if total else 0.0, 2),
    }
