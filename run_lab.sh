#!/usr/bin/env sh
# Light "Lab" look. Same logic and layout as run_signal.sh; only the theme layer differs.
IT_THEME=lab exec .venv/bin/python -m streamlit run app.py "$@"
