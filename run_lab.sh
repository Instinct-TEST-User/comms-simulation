#!/usr/bin/env sh
# Start the dashboard on the default Streamlit port (8501). Extra arguments are
# passed straight to Streamlit, so this also works for a different port.
exec .venv/bin/python -m streamlit run app.py "$@"
