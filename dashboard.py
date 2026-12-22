"""Streamlit pages and authenticated local camera workflows."""

from __future__ import annotations

import sys
import sqlite3
import time
from datetime import date, timedelta
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from attendance import (
    attendance_csv,
    attendance_frame,
    daily_summary,
    mark_attendance,
    monthly_summary,
    recent_attendance,
    student_attendance_summary,
    today_summary,
)
from config import (
    ConfigurationError,
    get_face_data_key,
    is_admin_configured,
    load_settings,
    save_settings,
    verify_admin,
)
from database import (
    BiometricDataError,
    DuplicateStudentError,
    count_students,
    delete_student,
    get_student,
    initialize_database,
    list_students,
    load_face_templates,
)
from face_recognition import (
    FaceEngine,
    FaceInputError,
    FaceMatch,
    FaceModelError,
    TemporalPresentationGuard,
)
from registration import (
    REQUIRED_CAPTURE_ANGLES,
    complete_registration,
    validate_student_details,
)


@st.cache_resource(show_spinner=False)
def _face_engine() -> FaceEngine:
    return FaceEngine()


def _style() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #17243b;
            --muted: #718096;
            --line: #e5eaf2;
            --blue: #3366e8;
            --surface: #ffffff;
        }
        .stApp {
            background:
                radial-gradient(ellipse at 82% 0%, rgba(86, 132, 255, .08), transparent 35%),
                #f4f7fb;
        }
        [data-testid="stHeader"], [data-testid="stMain"] { background: transparent; }
        .block-container {
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(165deg, #101b31 0%, #142544 58%, #1a3156 100%);
            border-right: 1px solid rgba(255,255,255,.07);
        }
        [data-testid="stSidebar"] > div:first-child { padding: 1.25rem 1rem; }
        [data-testid="stSidebar"] * { color: #e6edf9; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 10px;
            padding: .38rem .55rem;
            transition: background .18s ease, transform .18s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(255,255,255,.09);
            transform: translateX(2px);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: rgba(91, 135, 255, .22);
            box-shadow: inset 3px 0 #83a5ff;
            color: #ffffff;
        }
        .brand-lockup {
            display: flex; align-items: center; gap: 12px;
            padding: 4px 4px 16px;
        }
        .brand-mark {
            display: grid; place-items: center; flex: 0 0 42px; height: 42px;
            border-radius: 13px; color: white; font-size: 15px; font-weight: 800;
            letter-spacing: -.5px;
            background: linear-gradient(145deg, #5285ff, #704ee8);
            box-shadow: 0 7px 20px rgba(62, 102, 220, .36);
        }
        .brand-name { color: #fff; font-size: 15px; font-weight: 750; letter-spacing: .1px; }
        .brand-caption { color: #9aacc9; font-size: 10px; font-weight: 700; letter-spacing: 1.6px; }
        .sidebar-status {
            display: flex; align-items: center; gap: 8px; margin: 0 4px 12px;
            color: #a9bad4; font-size: 10px; font-weight: 700; letter-spacing: 1.1px;
        }
        .status-dot {
            width: 7px; height: 7px; border-radius: 50%; background: #3bd39a;
            box-shadow: 0 0 0 4px rgba(59,211,154,.12);
        }
        [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
        [data-testid="stMetric"] {
            min-height: 132px;
            background: var(--surface);
            padding: 20px 21px;
            border: 1px solid var(--line);
            border-top: 3px solid #dce7ff;
            border-radius: 16px;
            box-shadow: 0 5px 18px rgba(25, 45, 80, .045);
            transition: transform .18s ease, box-shadow .18s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 24px rgba(25, 45, 80, .09);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted); font-size: 13px; font-weight: 650;
        }
        [data-testid="stMetricValue"] {
            color: var(--ink); font-size: 30px; font-weight: 760; letter-spacing: -.8px;
        }
        h1, h2, h3 { color: var(--ink); letter-spacing: -.45px; }
        h1 { font-size: 2rem; font-weight: 760; }
        h2 { font-size: 1.35rem; font-weight: 720; }
        h3 { font-size: 1.05rem; font-weight: 700; }
        [data-testid="stCaptionContainer"] { color: var(--muted); }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line); border-radius: 13px; overflow: hidden;
            box-shadow: 0 3px 12px rgba(25, 45, 80, .035);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line); border-radius: 16px;
            box-shadow: 0 4px 14px rgba(25, 45, 80, .035);
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        [data-testid="stImage"] img { border-radius: 14px; }
        [data-baseweb="input"] > div, [data-baseweb="select"] > div,
        [data-baseweb="textarea"] > div {
            border-radius: 10px; border-color: #dce3ee;
        }
        .stButton > button, .stFormSubmitButton > button {
            border-radius: 10px; min-height: 42px; font-weight: 650;
            transition: transform .16s ease, box-shadow .16s ease;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            transform: translateY(-1px); box-shadow: 0 5px 14px rgba(35, 57, 91, .12);
        }
        button[kind="primary"] {
            border: 0; background: linear-gradient(110deg, #3265e8, #5756e9);
            color: #fff;
        }
        .page-kicker {
            margin: 0 0 4px; color: var(--blue); font-size: 10px; font-weight: 800;
            letter-spacing: 1.8px; text-transform: uppercase;
        }
        .dashboard-hero {
            display: flex; justify-content: space-between; align-items: center; gap: 20px;
            margin: 4px 0 20px; padding: 20px 24px; color: #f7f9ff;
            border: 1px solid rgba(255,255,255,.1); border-radius: 17px;
            background:
                radial-gradient(circle at 88% 20%, rgba(255,255,255,.18), transparent 23%),
                linear-gradient(108deg, #172b4d 0%, #28528c 62%, #465bd1 100%);
            box-shadow: 0 12px 28px rgba(34, 64, 115, .16);
        }
        .dashboard-hero strong { display: block; color: #fff; font-size: 17px; }
        .dashboard-hero span { display: block; margin-top: 4px; color: #d4e0f6; font-size: 13px; }
        .hero-date {
            flex: 0 0 auto; padding: 9px 13px; border: 1px solid rgba(255,255,255,.22);
            border-radius: 10px; background: rgba(255,255,255,.1); color: #fff !important;
            font-size: 12px !important; font-weight: 650;
        }
        .auth-banner {
            display: flex; align-items: center; gap: 14px; margin: .5rem 0 1.3rem;
            padding: 16px 18px; border: 1px solid #e1e9fa; border-radius: 15px;
            background: linear-gradient(110deg, #edf3ff, #f8f9ff);
        }
        .auth-banner-mark {
            display: grid; place-items: center; width: 44px; height: 44px;
            border-radius: 13px; background: linear-gradient(145deg, #5285ff, #704ee8);
            color: #fff; font-size: 15px; font-weight: 800;
        }
        .auth-banner strong { display: block; color: var(--ink); font-size: 15px; }
        .auth-banner span { color: var(--muted); font-size: 12px; }
        .privacy-note {
            background: #eff6ff; border-left: 4px solid #2563eb; padding: 14px 17px;
            border-radius: 10px; color: #1e3a8a; line-height: 1.6;
        }
        @media (max-width: 760px) {
            .block-container { padding: 1rem 1rem 2rem; }
            .dashboard-hero { align-items: flex-start; flex-direction: column; padding: 18px; }
            [data-testid="stMetric"] { min-height: 110px; padding: 14px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _login() -> bool:
    st.markdown(
        """
        <div class="auth-banner">
            <div class="auth-banner-mark">CA</div>
            <div>
                <strong>Campus Attendance</strong>
                <span>Private, local-first attendance management</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.title("Campus Attendance")
    st.caption("Secure administrator workspace")
    try:
        configured = is_admin_configured()
    except ConfigurationError as exc:
        st.error(f"Administrator configuration could not be read: {exc}")
        return False
    if not configured:
        st.warning(
            "The administrator account has not been configured. From the project folder run "
            "`python config.py --init-admin`, then refresh this page."
        )
        return False
    with st.form("admin_login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if submitted:
        if verify_admin(username, password):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Sign-in failed. Check your username and password.")
    return False


def _read_camera_image(uploaded: Any) -> np.ndarray:
    encoded = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise FaceInputError("The camera image could not be decoded. Please capture it again.")
    return image


def _capture_registration_page() -> None:
    st.header("Register a student")
    registration_message = st.session_state.pop("registration_message", None)
    if registration_message:
        st.success(registration_message)
    st.markdown(
        '<div class="privacy-note">Obtain the student’s informed, voluntary consent before '
        "capturing any face data. Only encrypted face embeddings are retained; camera images "
        "are not saved.</div>",
        unsafe_allow_html=True,
    )

    draft = st.session_state.get("registration_draft")
    if draft is None:
        with st.form("student_details"):
            col1, col2 = st.columns(2)
            student_id = col1.text_input("Student ID", max_chars=32)
            name = col2.text_input("Full name", max_chars=100)
            department = col1.text_input("Department", max_chars=80)
            year = col2.number_input("Year", min_value=1, max_value=8, step=1, value=1)
            consent = st.checkbox(
                "I confirm the student has given informed consent to collect and store "
                "encrypted face embeddings for attendance."
            )
            submitted = st.form_submit_button("Continue to face capture", type="primary")
        if submitted:
            try:
                details = validate_student_details(student_id, name, department, year)
                if not consent:
                    raise ValueError("Confirm informed consent before continuing.")
                if get_student(details[0]) is not None:
                    raise DuplicateStudentError(f"Student ID {details[0]} is already registered.")
                st.session_state["registration_draft"] = {
                    "student_id": details[0],
                    "name": details[1],
                    "department": details[2],
                    "year": details[3],
                    "consent": True,
                    "captures": [],
                }
                st.rerun()
            except (ValueError, DuplicateStudentError) as exc:
                st.error(str(exc))
        return

    captures: list[tuple[np.ndarray, str]] = draft["captures"]
    st.subheader(f"{draft['name']} · {draft['student_id']}")
    st.caption(f"Accepted face views: {len(captures)} of {len(REQUIRED_CAPTURE_ANGLES)}")
    if len(captures) < len(REQUIRED_CAPTURE_ANGLES):
        angle = REQUIRED_CAPTURE_ANGLES[len(captures)]
        prompts = {
            "front": "Look straight at the camera.",
            "left": "Turn your face slightly to your left.",
            "right": "Turn your face slightly to your right.",
        }
        st.info(f"Capture {angle} view: {prompts[angle]}")
        uploaded = st.camera_input(
            "Take a face capture",
            key=f"registration_camera_{len(captures)}",
        )
        if uploaded is not None:
            st.image(uploaded, caption="Preview — the original image will not be stored.")
            if st.button("Use this capture", key=f"use_capture_{len(captures)}"):
                try:
                    image = _read_camera_image(uploaded)
                    vector = _face_engine().extract_one(image)
                    captures.append((vector, angle))
                    draft["captures"] = captures
                    st.session_state["registration_draft"] = draft
                    st.rerun()
                except (FaceInputError, FaceModelError) as exc:
                    st.error(str(exc))
    else:
        st.success("All three views passed face-count, sharpness, lighting, and size checks.")
        if st.button("Save student and encrypted face templates", type="primary"):
            try:
                complete_registration(
                    student_id=str(draft["student_id"]),
                    name=str(draft["name"]),
                    department=str(draft["department"]),
                    year=int(draft["year"]),
                    captures=captures,
                    consent_given=bool(draft["consent"]),
                )
                del st.session_state["registration_draft"]
                st.session_state["registration_message"] = (
                    "Student registered. Face templates are encrypted at rest."
                )
                st.rerun()
            except (ValueError, DuplicateStudentError, ConfigurationError) as exc:
                st.error(str(exc))
    if st.button("Cancel registration"):
        st.session_state.pop("registration_draft", None)
        st.rerun()


def _draw_matches(frame: np.ndarray, matches: list[FaceMatch], names: dict[str, str]) -> np.ndarray:
    annotated = frame.copy()
    for match in matches:
        x, y, width, height = match.box
        is_known = match.student_id is not None
        color = (37, 150, 85) if is_known else (55, 85, 220)
        label = (
            f"{names.get(match.student_id, match.student_id)} · {match.student_id}"
            if is_known
            else "Unknown Person"
        )
        if match.quality_message:
            label = "Low quality — adjust position"
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        cv2.putText(
            annotated,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def _release_camera() -> None:
    camera = st.session_state.pop("scanner_camera", None)
    if camera is not None:
        camera.release()
    st.session_state["scanner_running"] = False
    st.session_state.pop("scanner_templates", None)
    st.session_state.pop("scanner_names", None)
    st.session_state.pop("scanner_guards", None)
    st.session_state.pop("scanner_cooldowns", None)


@st.fragment(run_every=0.25)
def _scanner_fragment(mark_attendance_mode: bool) -> None:
    camera = st.session_state.get("scanner_camera")
    if not st.session_state.get("scanner_running") or camera is None:
        return
    success, frame = camera.read()
    if not success or frame is None:
        st.error("The camera stopped returning frames. Check the camera connection and permission.")
        _release_camera()
        return

    settings = load_settings()
    try:
        matches = _face_engine().recognize(
            frame,
            st.session_state["scanner_templates"],
            float(settings["recognition_threshold"]),
        )
    except (FaceModelError, FaceInputError, ConfigurationError) as exc:
        st.error(str(exc))
        _release_camera()
        return

    names: dict[str, str] = st.session_state["scanner_names"]
    annotated = _draw_matches(frame, matches, names)
    if mark_attendance_mode:
        guards: dict[str, TemporalPresentationGuard] = st.session_state["scanner_guards"]
        cooldowns: dict[str, float] = st.session_state["scanner_cooldowns"]
        observed_student_ids = {
            match.student_id
            for match in matches
            if match.student_id is not None and not match.quality_message
        }
        for student_id, guard in guards.items():
            if student_id not in observed_student_ids:
                guard.reset()
        observed_this_frame: set[str] = set()
        for match in matches:
            if match.student_id is None or match.quality_message:
                continue
            if match.student_id in observed_this_frame:
                continue
            observed_this_frame.add(match.student_id)
            guard = guards.setdefault(match.student_id, TemporalPresentationGuard())
            confirmed = guard.observe(match.student_id, frame, match.box)
            if confirmed and time.monotonic() - cooldowns.get(match.student_id, 0.0) >= 10:
                try:
                    record, newly_recorded = mark_attendance(match.student_id)
                except (ValueError, sqlite3.Error) as exc:
                    st.error(f"Could not record attendance: {exc}")
                    continue
                cooldowns[match.student_id] = time.monotonic()
                st.session_state["last_attendance_confirmation"] = (
                    f"{record['name']} ({record['student_id']}) — "
                    f"{'attendance recorded' if newly_recorded else 'already marked present today'} "
                    f"at {record['attendance_time']}."
                )

    display = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(display, channels="RGB", width="stretch")
    if not matches:
        st.caption("No face detected. Center one person in view.")
    elif any(match.student_id is None for match in matches):
        st.warning("Unknown Person — this face does not meet the configured match threshold.")
    else:
        st.caption("Face similarity is an estimate, not a guarantee of identity.")
    if mark_attendance_mode:
        message = st.session_state.pop("last_attendance_confirmation", None)
        if message:
            st.success(message)
    if st.button("Stop camera", key=f"stop_camera_{mark_attendance_mode}"):
        _release_camera()
        st.rerun()


def _start_scanner(mark_attendance_mode: bool) -> None:
    try:
        key = get_face_data_key()
        templates = load_face_templates(key)
        if not templates:
            st.error("No face templates are registered yet. Register students before starting.")
            return
        settings = load_settings()
        camera_index = int(settings["camera_index"])
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(camera_index, backend)
        if not camera.isOpened():
            camera.release()
            st.error(
                f"Could not open camera {camera_index}. Check that it is connected, not in use "
                "by another app, and permitted by your operating system."
            )
            return
        st.session_state["scanner_camera"] = camera
        st.session_state["scanner_templates"] = templates
        st.session_state["scanner_names"] = {
            str(student["student_id"]): str(student["name"]) for student in list_students()
        }
        st.session_state["scanner_guards"] = {}
        st.session_state["scanner_cooldowns"] = {}
        st.session_state["scanner_running"] = True
        st.session_state["scanner_mode"] = mark_attendance_mode
        st.rerun()
    except (
        BiometricDataError,
        FaceModelError,
        ConfigurationError,
        OSError,
        sqlite3.Error,
    ) as exc:
        st.error(str(exc))


def _live_page(mark_attendance_mode: bool) -> None:
    title = "Mark attendance" if mark_attendance_mode else "Live face recognition"
    st.header(title)
    st.caption(
        "Local webcam processing with YuNet face detection and SFace embeddings. "
        "Unknown faces are not recorded."
    )
    if mark_attendance_mode:
        st.info(
            "A match must persist across several changing camera frames before attendance is "
            "recorded. The database prevents a second entry for the same student on the same day."
        )
    if st.session_state.get("scanner_running"):
        if st.session_state.get("scanner_mode") != mark_attendance_mode:
            st.warning("Stop the active camera before opening the other scanner mode.")
            return
        _scanner_fragment(mark_attendance_mode)
    elif st.button("Start camera", type="primary"):
        _start_scanner(mark_attendance_mode)


def _home_page() -> None:
    st.markdown('<div class="page-kicker">CAMPUS · OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Attendance overview")
    st.caption("A live snapshot of student attendance and recent activity.")
    st.markdown(
        f"""
        <div class="dashboard-hero">
            <div>
                <strong>Your attendance, at a glance</strong>
                <span>Track check-ins, spot absences, and keep the day moving.</span>
            </div>
            <div class="hero-date">TODAY&nbsp;&nbsp;·&nbsp;&nbsp;{date.today():%d %b %Y}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    summary = today_summary()
    columns = st.columns(4)
    columns[0].metric("Registered students", summary["total"])
    columns[1].metric("Present today", summary["present"])
    columns[2].metric("Absent today", summary["absent"])
    columns[3].metric("Attendance today", f"{summary['percentage']:.1f}%")

    chart_start = date.today() - timedelta(days=13)
    chart = daily_summary(chart_start, date.today()).set_index("date")
    left, right = st.columns([1.5, 1])
    with left:
        st.subheader("Daily check-ins · last 14 days")
        st.bar_chart(chart[["present", "absent"]], color=["#2563eb", "#dbeafe"])
    with right:
        st.subheader("Attendance rate")
        st.line_chart(chart[["attendance_percent"]], color="#10b981")
    st.subheader("Recent check-ins")
    recent = recent_attendance()
    if recent.empty:
        st.info("There are no attendance records for today yet.")
    else:
        st.dataframe(recent, hide_index=True, width="stretch")
    st.caption(f"{count_students()} student records are currently registered.")


def _student_management_page() -> None:
    st.header("Student management")
    deletion_message = st.session_state.pop("student_delete_message", None)
    if deletion_message:
        st.success(deletion_message)
    students = list_students()
    if not students:
        st.info("No students registered yet.")
        return
    st.dataframe(pd.DataFrame(students), hide_index=True, width="stretch")
    st.divider()
    st.subheader("Delete student and associated data")
    st.warning(
        "Deleting a student permanently removes their encrypted face templates and attendance "
        "history from this database."
    )
    ids = [str(student["student_id"]) for student in students]
    with st.form("delete_student"):
        selected_id = st.selectbox("Student", ids)
        confirm = st.checkbox("I understand this permanently deletes the selected record.")
        submitted = st.form_submit_button("Delete student", type="primary")
    if submitted:
        if not confirm:
            st.error("Confirm the deletion before continuing.")
        elif delete_student(selected_id):
            st.session_state["student_delete_message"] = (
                f"Deleted student {selected_id} and associated data."
            )
            st.rerun()
        else:
            st.error("The student record was not found.")


def _attendance_records_page() -> None:
    st.header("Attendance records")
    col1, col2, col3 = st.columns(3)
    start = col1.date_input("From", value=date.today())
    end = col2.date_input("To", value=date.today())
    students = list_students()
    student_ids = ["All students", *[str(item["student_id"]) for item in students]]
    selected = col3.selectbox("Student", student_ids)
    if start > end:
        st.error("The start date must be on or before the end date.")
        return
    frame = attendance_frame(start, end, None if selected == "All students" else selected)
    if frame.empty:
        st.info("No attendance records match these filters.")
    else:
        st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button(
            "Download filtered CSV",
            data=attendance_csv(start, end, None if selected == "All students" else selected),
            file_name=f"attendance_{start.isoformat()}_{end.isoformat()}.csv",
            mime="text/csv",
        )


def _reports_page() -> None:
    st.header("Attendance reports")
    st.caption("Date ranges are inclusive. Percentages treat every calendar day in the range as a scheduled day.")
    col1, col2, col3 = st.columns(3)
    start = col1.date_input("Report from", value=date.today().replace(day=1))
    end = col2.date_input("Report to", value=date.today())
    students = list_students()
    student_ids = ["All students", *[str(item["student_id"]) for item in students]]
    selected = col3.selectbox("Report student", student_ids)
    if start > end:
        st.error("The report start date must be on or before the end date.")
        return
    selected_id = None if selected == "All students" else selected
    frame = attendance_frame(start, end, selected_id)
    st.subheader("Filtered attendance")
    if frame.empty:
        st.info("No check-ins were found in this report range.")
    else:
        st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "Export attendance CSV",
        data=attendance_csv(start, end, selected_id),
        file_name=f"attendance_report_{start.isoformat()}_{end.isoformat()}.csv",
        mime="text/csv",
        type="primary",
    )

    st.subheader("Daily summary")
    daily = daily_summary(start, end)
    if selected_id:
        filtered_counts = attendance_frame(start, end, selected_id)
        counts = filtered_counts["attendance_date"].value_counts().to_dict()
        daily["present"] = daily["date"].map(counts).fillna(0).astype(int)
        daily["total_students"] = 1
        daily["absent"] = 1 - daily["present"]
        daily["attendance_percent"] = daily["present"].mul(100.0)
    st.dataframe(daily, hide_index=True, width="stretch")
    if not daily.empty:
        st.bar_chart(daily.set_index("date")[["present", "absent"]])

    st.subheader("Monthly summary")
    monthly = monthly_summary(start, end)
    if selected_id:
        counts = frame.groupby(frame["attendance_date"].str.slice(0, 7)).size()
        monthly["present_marks"] = monthly["month"].map(counts).fillna(0).astype(int)
        days_per_month = daily.assign(month=daily["date"].str.slice(0, 7)).groupby("month").size()
        monthly["possible_marks"] = monthly["month"].map(days_per_month).fillna(0).astype(int)
        monthly["attendance_percent"] = monthly.apply(
            lambda row: round(
                row["present_marks"] / row["possible_marks"] * 100
                if row["possible_marks"]
                else 0,
                2,
            ),
            axis=1,
        )
    st.dataframe(monthly, hide_index=True, width="stretch")
    st.subheader("Student attendance percentages")
    percentages = student_attendance_summary(start, end)
    if selected_id:
        percentages = percentages[percentages["student_id"] == selected_id]
    st.dataframe(percentages, hide_index=True, width="stretch")


def _settings_page() -> None:
    st.header("Settings")
    settings = load_settings()
    st.markdown(
        '<div class="privacy-note">Recognition threshold controls how similar an embedding '
        "must be before a face is matched. Higher values reduce false matches but can increase "
        "unknown results. Test with consented users and do not use this score as proof of identity."
        "</div>",
        unsafe_allow_html=True,
    )
    with st.form("settings"):
        threshold = st.slider(
            "SFace cosine-similarity threshold",
            min_value=0.2,
            max_value=0.8,
            value=float(settings["recognition_threshold"]),
            step=0.005,
            format="%.3f",
        )
        camera_index = st.number_input(
            "OpenCV camera index",
            min_value=0,
            max_value=20,
            value=int(settings["camera_index"]),
            step=1,
        )
        submitted = st.form_submit_button("Save settings", type="primary")
    if submitted:
        try:
            save_settings(recognition_threshold=threshold, camera_index=int(camera_index))
            st.success("Settings saved locally.")
        except ValueError as exc:
            st.error(str(exc))
    st.subheader("Privacy and camera safeguards")
    st.markdown(
        """
        - Face matching and attendance processing run locally on this computer.
        - Face embeddings are encrypted with a local Fernet key; losing the key makes templates
          unreadable. Keep a protected backup of `.streamlit/secrets.toml`.
        - Attendance capture requires several matching frames with visible pixel changes. This
          only rejects a frozen image stream: a replayed video or sophisticated presentation
          attack can still pass. This is **not** reliable liveness verification.
        - Face recognition can be wrong and performance varies with lighting, pose, camera quality,
          and demographic factors. Provide a manual review/attendance alternative.
        - Do not expose this local Streamlit app to an untrusted network. Delete student records
          when consent is withdrawn or the data is no longer needed.
        """
    )


def _render_page(page: str) -> None:
    if page == "Home Dashboard":
        _home_page()
    elif page == "Student Registration":
        _capture_registration_page()
    elif page == "Face Recognition":
        _live_page(mark_attendance_mode=False)
    elif page == "Mark Attendance":
        _live_page(mark_attendance_mode=True)
    elif page == "Attendance Records":
        _attendance_records_page()
    elif page == "Reports":
        _reports_page()
    elif page == "Student Management":
        _student_management_page()
    elif page == "Settings":
        _settings_page()


def run_app() -> None:
    st.set_page_config(
        page_title="Campus Attendance",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _style()
    try:
        initialize_database()
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        st.error(f"Could not initialize the local attendance database: {exc}")
        st.stop()
    if not st.session_state.get("authenticated", False):
        _login()
        st.stop()

    st.sidebar.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">CA</div>
            <div>
                <div class="brand-name">Campus</div>
                <div class="brand-caption">ATTENDANCE</div>
            </div>
        </div>
        <div class="sidebar-status"><span class="status-dot"></span> PRIVATE LOCAL INSTANCE</div>
        """,
        unsafe_allow_html=True,
    )
    pages = [
        "Home Dashboard",
        "Student Registration",
        "Face Recognition",
        "Mark Attendance",
        "Attendance Records",
        "Reports",
        "Student Management",
        "Settings",
    ]
    page = st.sidebar.radio("Navigation", pages, label_visibility="collapsed")
    expected_mode = {
        "Face Recognition": False,
        "Mark Attendance": True,
    }.get(page)
    if st.session_state.get("scanner_running") and (
        expected_mode is None
        or expected_mode != st.session_state.get("scanner_mode")
    ):
        _release_camera()
        st.sidebar.info("Camera stopped after leaving its active page.")
    if st.sidebar.button("Sign out", width="stretch"):
        _release_camera()
        st.session_state["authenticated"] = False
        st.rerun()
    try:
        _render_page(page)
    except ConfigurationError as exc:
        st.error(f"Configuration error: {exc}")
    except sqlite3.Error as exc:
        st.error(f"Database operation failed: {exc}")
