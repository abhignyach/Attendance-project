"""Run the Streamlit attendance management dashboard."""

import os

os.environ.setdefault("OPENCV_FORCE_DNN_ENGINE", "4")

from dashboard import run_app

run_app()
