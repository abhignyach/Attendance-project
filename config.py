"""Local configuration and first-run administrator setup."""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import tomllib
import getpass
from pathlib import Path

from cryptography.fernet import Fernet

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "attendance_reports"
ASSETS_DIR = BASE_DIR / "assets"
SECRETS_PATH = BASE_DIR / ".streamlit" / "secrets.toml"
SETTINGS_PATH = BASE_DIR / "dataset" / "settings.json"
DATABASE_PATH = Path(os.environ.get("ATTENDANCE_DB_PATH", DATASET_DIR / "attendance.db"))

DEFAULT_THRESHOLD = 0.363
DEFAULT_CAMERA_INDEX = 0
PBKDF2_ITERATIONS = 600_000


class ConfigurationError(RuntimeError):
    """Raised when required local configuration is missing or invalid."""


def load_secrets() -> dict[str, str]:
    if not SECRETS_PATH.is_file():
        return {}
    try:
        with SECRETS_PATH.open("rb") as secret_file:
            values = tomllib.load(secret_file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError(f"Could not read local secrets at {SECRETS_PATH}: {exc}") from exc
    return {key: value for key, value in values.items() if isinstance(value, str)}


def is_admin_configured() -> bool:
    values = load_secrets()
    return all(values.get(key) for key in ("admin_username", "admin_salt", "admin_password_hash"))


def is_encryption_configured() -> bool:
    return bool(load_secrets().get("face_data_key"))


def get_face_data_key() -> bytes:
    key = load_secrets().get("face_data_key")
    if not key:
        raise ConfigurationError(
            "Biometric encryption is not configured. Run `python config.py --init-admin` first."
        )
    try:
        Fernet(key.encode("ascii"))
    except (ValueError, TypeError) as exc:
        raise ConfigurationError("The local face-data encryption key is invalid.") from exc
    return key.encode("ascii")


def verify_admin(username: str, password: str) -> bool:
    values = load_secrets()
    expected_username = values.get("admin_username", "")
    salt = values.get("admin_salt", "")
    expected_hash = values.get("admin_password_hash", "")
    if not expected_username or not salt or not expected_hash:
        return False
    if not hmac.compare_digest(
        username.strip().encode("utf-8"), expected_username.encode("utf-8")
    ):
        return False
    actual_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), base64.urlsafe_b64decode(salt), PBKDF2_ITERATIONS
    ).hex()
    return hmac.compare_digest(actual_hash, expected_hash)


def _write_secrets(values: dict[str, str]) -> None:
    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{key} = {json.dumps(value)}\n" for key, value in values.items())
    temporary_path = SECRETS_PATH.with_suffix(".toml.tmp")
    temporary_path.write_text(content, encoding="utf-8")
    os.replace(temporary_path, SECRETS_PATH)


def initialize_admin(username: str, password: str) -> None:
    username = username.strip()
    if not 3 <= len(username) <= 64 or any(char in username for char in "\r\n"):
        raise ValueError("Administrator username must be 3 to 64 characters.")
    if len(password) < 12:
        raise ValueError("Choose an administrator password with at least 12 characters.")

    existing = load_secrets()
    if existing.get("admin_password_hash"):
        raise ConfigurationError(
            "An administrator is already configured. Delete the local secrets file only if you "
            "intend to reset access."
        )

    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    ).hex()
    values = {
        "admin_username": username,
        "admin_salt": base64.urlsafe_b64encode(salt).decode("ascii"),
        "admin_password_hash": password_hash,
        "face_data_key": Fernet.generate_key().decode("ascii"),
    }
    _write_secrets(values)


def load_settings() -> dict[str, int | float]:
    defaults: dict[str, int | float] = {
        "recognition_threshold": DEFAULT_THRESHOLD,
        "camera_index": DEFAULT_CAMERA_INDEX,
    }
    if not SETTINGS_PATH.is_file():
        return defaults
    try:
        stored = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            raise ValueError("settings must be a JSON object")
        threshold = float(stored.get("recognition_threshold", DEFAULT_THRESHOLD))
        camera_index = int(stored.get("camera_index", DEFAULT_CAMERA_INDEX))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Could not read local settings: {exc}") from exc
    if not 0.2 <= threshold <= 0.8 or not 0 <= camera_index <= 20:
        raise ConfigurationError("Local settings contain an out-of-range value.")
    return {"recognition_threshold": threshold, "camera_index": camera_index}


def save_settings(*, recognition_threshold: float, camera_index: int) -> None:
    if not 0.2 <= recognition_threshold <= 0.8:
        raise ValueError("Recognition threshold must be between 0.20 and 0.80.")
    if not 0 <= camera_index <= 20:
        raise ValueError("Camera index must be between 0 and 20.")
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = SETTINGS_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "recognition_threshold": recognition_threshold,
                "camera_index": camera_index,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary_path, SETTINGS_PATH)


def _initialize_admin_from_prompt() -> int:
    print("Create the local administrator account.")
    username = input("Username: ").strip()
    password = getpass.getpass("Password (at least 12 characters): ")
    confirmation = getpass.getpass("Confirm password: ")
    if not hmac.compare_digest(password, confirmation):
        print("Passwords do not match.", file=sys.stderr)
        return 1
    try:
        initialize_admin(username, password)
    except (ConfigurationError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"Administrator configured. Secrets were saved locally to {SECRETS_PATH}.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local settings for the attendance application.")
    parser.add_argument("--init-admin", action="store_true", help="Create the first administrator.")
    arguments = parser.parse_args()
    if arguments.init_admin:
        raise SystemExit(_initialize_admin_from_prompt())
    parser.print_help()
