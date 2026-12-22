"""Student detail validation and consent-gated biometric registration."""

from __future__ import annotations

import re
from datetime import date
from typing import Sequence

import numpy as np

from config import get_face_data_key
from database import DuplicateStudentError, register_student as persist_student

STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
REQUIRED_CAPTURE_ANGLES = ("front", "left", "right")


def validate_student_details(
    student_id: str, name: str, department: str, year: int | str
) -> tuple[str, str, str, int]:
    normalized_id = student_id.strip().upper()
    normalized_name = " ".join(name.split())
    normalized_department = " ".join(department.split())
    if not STUDENT_ID_PATTERN.fullmatch(normalized_id):
        raise ValueError("Student ID must be 1-32 letters, numbers, dashes, or underscores.")
    if not 2 <= len(normalized_name) <= 100:
        raise ValueError("Full name must be between 2 and 100 characters.")
    if not 2 <= len(normalized_department) <= 80:
        raise ValueError("Department must be between 2 and 80 characters.")
    try:
        normalized_year = int(year)
    except (ValueError, TypeError) as exc:
        raise ValueError("Year must be a whole number from 1 to 8.") from exc
    if not 1 <= normalized_year <= 8:
        raise ValueError("Year must be a whole number from 1 to 8.")
    return normalized_id, normalized_name, normalized_department, normalized_year


def complete_registration(
    *,
    student_id: str,
    name: str,
    department: str,
    year: int | str,
    captures: Sequence[tuple[np.ndarray, str]],
    consent_given: bool,
) -> None:
    if not consent_given:
        raise ValueError("The student must provide informed consent before biometric collection.")
    if len(captures) < len(REQUIRED_CAPTURE_ANGLES):
        raise ValueError("Capture the front, left, and right face views before registering.")
    angles = [angle for _, angle in captures]
    if not all(angle in angles for angle in REQUIRED_CAPTURE_ANGLES):
        raise ValueError("Capture one face image for each required angle: front, left, and right.")

    normalized_id, normalized_name, normalized_department, normalized_year = (
        validate_student_details(student_id, name, department, year)
    )
    persist_student(
        student_id=normalized_id,
        name=normalized_name,
        department=normalized_department,
        year=normalized_year,
        registration_date=date.today(),
        embeddings=captures,
        encryption_key=get_face_data_key(),
    )


__all__ = [
    "DuplicateStudentError",
    "REQUIRED_CAPTURE_ANGLES",
    "complete_registration",
    "validate_student_details",
]
