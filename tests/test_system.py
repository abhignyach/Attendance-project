from __future__ import annotations

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cryptography.fernet import Fernet

import database
import config
from attendance import (
    attendance_csv,
    attendance_frame,
    daily_summary,
    mark_attendance,
    monthly_summary,
    student_attendance_summary,
)
from face_recognition import TemporalPresentationGuard
from database import (
    BiometricDataError,
    DuplicateStudentError,
    delete_student,
    initialize_database,
    list_students,
    load_face_templates,
)
from registration import complete_registration, validate_student_details


class AttendanceSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "test_attendance.sqlite"
        self.encryption_key = Fernet.generate_key()
        initialize_database(self.database_path)
        self.database_patch = patch.object(database, "DATABASE_PATH", self.database_path)
        self.database_patch.start()
        self.key_patch = patch("registration.get_face_data_key", return_value=self.encryption_key)
        self.key_patch.start()

    def tearDown(self) -> None:
        self.key_patch.stop()
        self.database_patch.stop()
        self.temporary_directory.cleanup()

    def _register_student(self, student_id: str = "STU-001") -> None:
        captures = [
            (np.full(128, value, dtype=np.float32), angle)
            for value, angle in zip((0.1, 0.2, 0.3), ("front", "left", "right"))
        ]
        complete_registration(
            student_id=student_id,
            name="Alex Student",
            department="Computer Science",
            year=2,
            captures=captures,
            consent_given=True,
        )

    def test_database_creation_and_consent_gated_student_registration(self) -> None:
        self._register_student()
        students = list_students()
        self.assertEqual(len(students), 1)
        self.assertEqual(students[0]["student_id"], "STU-001")
        self.assertEqual(students[0]["face_samples"], 3)

    def test_duplicate_student_id_is_rejected(self) -> None:
        self._register_student()
        with self.assertRaises(DuplicateStudentError):
            self._register_student()

    def test_face_templates_are_encrypted_and_student_deletion_cascades(self) -> None:
        self._register_student()
        templates = load_face_templates(self.encryption_key)
        self.assertEqual(len(templates["STU-001"]), 3)
        with self.assertRaises(BiometricDataError):
            load_face_templates(Fernet.generate_key())
        mark_attendance("STU-001", datetime(2026, 12, 22, 9, 15, 30))
        self.assertTrue(delete_student("STU-001"))
        self.assertEqual(list_students(), [])
        self.assertEqual(load_face_templates(self.encryption_key), {})
        self.assertEqual(attendance_frame(date(2026, 12, 22), date(2026, 12, 22)).shape[0], 0)

    def test_registration_requires_consent_and_all_capture_angles(self) -> None:
        with self.assertRaisesRegex(ValueError, "informed consent"):
            complete_registration(
                student_id="STU-001",
                name="Alex Student",
                department="Computer Science",
                year=2,
                captures=[],
                consent_given=False,
            )
        with self.assertRaisesRegex(ValueError, "front, left, and right"):
            complete_registration(
                student_id="STU-001",
                name="Alex Student",
                department="Computer Science",
                year=2,
                captures=[(np.ones(128, dtype=np.float32), "front")] * 3,
                consent_given=True,
            )

    def test_invalid_student_details_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Student ID"):
            validate_student_details("bad id!", "Alex Student", "Computer Science", 2)
        with self.assertRaisesRegex(ValueError, "Year"):
            validate_student_details("STU-002", "Alex Student", "Computer Science", 9)

    def test_admin_password_is_hashed_and_verified(self) -> None:
        secrets_path = Path(self.temporary_directory.name) / "secrets.toml"
        with patch.object(config, "SECRETS_PATH", secrets_path):
            config.initialize_admin("test-admin", "a-long-test-password")
            self.assertTrue(config.verify_admin("test-admin", "a-long-test-password"))
            self.assertFalse(config.verify_admin("test-admin", "incorrect-password"))
            self.assertNotIn(
                "a-long-test-password", secrets_path.read_text(encoding="utf-8")
            )

    def test_presentation_guard_requires_changing_consecutive_frames(self) -> None:
        guard = TemporalPresentationGuard(required_frames=3)
        box = (0, 0, 100, 100)
        frozen = np.zeros((120, 120, 3), dtype=np.uint8)
        for _ in range(5):
            self.assertFalse(guard.observe("STU-001", frozen, box))
        guard.reset()
        self.assertFalse(guard.observe("STU-001", np.full_like(frozen, 20), box))
        self.assertFalse(guard.observe("STU-001", np.full_like(frozen, 40), box))
        self.assertTrue(guard.observe("STU-001", np.full_like(frozen, 60), box))
        self.assertFalse(guard.observe(None, frozen, box))

    def test_attendance_insertion_and_duplicate_daily_prevention(self) -> None:
        self._register_student()
        first, was_created = mark_attendance(
            "STU-001", datetime(2026, 12, 22, 9, 15, 30)
        )
        second, was_created_again = mark_attendance(
            "STU-001", datetime(2026, 12, 22, 10, 0, 0)
        )
        self.assertTrue(was_created)
        self.assertFalse(was_created_again)
        self.assertEqual(first["attendance_time"], "09:15:30")
        self.assertEqual(second["attendance_time"], "09:15:30")
        self.assertEqual(len(attendance_frame(date(2026, 12, 22), date(2026, 12, 22))), 1)

    def test_attendance_report_csv_and_daily_summary(self) -> None:
        self._register_student()
        mark_attendance("STU-001", datetime(2026, 12, 22, 9, 15, 30))
        csv_text = attendance_csv(date(2026, 12, 22), date(2026, 12, 22)).decode("utf-8-sig")
        self.assertIn("student_id,name,department", csv_text)
        self.assertIn("STU-001", csv_text)
        summary = daily_summary(date(2026, 12, 22), date(2026, 12, 23))
        self.assertEqual(summary.loc[0, "present"], 1)
        self.assertEqual(summary.loc[1, "absent"], 1)
        self.assertEqual(summary.loc[0, "attendance_percent"], 100.0)

    def test_student_filter_and_monthly_attendance_percentage(self) -> None:
        self._register_student("STU-001")
        self._register_student("STU-002")
        mark_attendance("STU-001", datetime(2026, 12, 22, 9, 15, 30))
        filtered = attendance_frame(
            date(2026, 12, 22), date(2026, 12, 23), student_id="STU-001"
        )
        self.assertEqual(len(filtered), 1)
        monthly = monthly_summary(date(2026, 12, 22), date(2026, 12, 23))
        self.assertEqual(monthly.loc[0, "present_marks"], 1)
        self.assertEqual(monthly.loc[0, "possible_marks"], 4)
        self.assertEqual(monthly.loc[0, "attendance_percent"], 25.0)
        per_student = student_attendance_summary(
            date(2026, 12, 22), date(2026, 12, 23)
        ).set_index("student_id")
        self.assertEqual(per_student.loc["STU-001", "attendance_percent"], 50.0)
        self.assertEqual(per_student.loc["STU-002", "attendance_percent"], 0.0)

    def test_invalid_attendance_date_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "on or before"):
            attendance_frame(date(2026, 12, 23), date(2026, 12, 22))


if __name__ == "__main__":
    unittest.main()
