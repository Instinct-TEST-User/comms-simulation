#!/usr/bin/env sh
# Dark "Signal" look. Same logic and layout as run_lab.sh; only the theme layer differs.
IT_THEME=signal exec .venv/bin/python -m streamlit run app.py \
  --theme.base dark \
  --theme.primaryColor "#22D3EE" \
  --theme.backgroundColor "#0B1220" \
  --theme.secondaryBackgroundColor "#151E2E" \
  --theme.textColor "#E4ECF7" "$@"
