"""Visual layer for the dashboard.

The transmission logic lives in ``infotheory/`` and the page structure lives in
``app.py``. Neither changes between the two delivered looks: only this module
does. Both builds run the same code; the look is chosen with the ``IT_THEME``
environment variable (default ``lab``).

    IT_THEME=lab    streamlit run app.py
    IT_THEME=signal streamlit run app.py --theme.base dark \
        --theme.primaryColor "#22D3EE" --theme.backgroundColor "#0B1220" \
        --theme.secondaryBackgroundColor "#151E2E" --theme.textColor "#E4ECF7"

The matching command lines are also in ``run_lab.sh`` and ``run_signal.sh``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True, slots=True)
class Theme:
    key: str
    label: str
    masthead: str
    css: str


_LAB_CSS = """
.stMainBlockContainer {max-width: 1220px; padding-top: 2.65rem;}
.project-masthead {
  color: inherit;
  background: rgba(42, 127, 138, 0.10);
  border: 1px solid rgba(42, 127, 138, 0.30);
  border-left: 5px solid #2A7F8A;
  border-radius: 12px; padding: 0.9rem 1.5rem 1.1rem;
  margin-bottom: 0.65rem;
}
.project-masthead h1 {
  color: inherit; font-size: clamp(1.8rem, 3.6vw, 2.6rem);
  line-height: 1.12; margin: 0; padding: 0.3rem 0 0.45rem;
}
.project-masthead p {color: inherit; opacity: 0.82; margin: 0;}
.st-key-recon_titles {margin-bottom: -0.5rem;}
.st-key-recon_bodies [data-testid="stImage"] img {
  box-sizing: border-box; border-radius: .5rem;
  border: 1px solid rgba(42, 127, 138, 0.35);
}
.failed {
  color: #B3261E; background: rgba(179, 38, 30, 0.10);
  border-radius: 2px; padding: 0 1px;
}
.flipped {color: #B3261E; font-weight: 700; background: rgba(179, 38, 30, 0.12); border-radius: 2px;}
.signal-text {
  white-space: pre-wrap; overflow-wrap: anywhere; overflow: auto;
  max-height: 17rem; min-height: 3rem; padding: .65rem .75rem;
  border: 1px solid rgba(42, 127, 138, 0.35);
  background: rgba(42, 127, 138, 0.05);
  border-radius: .5rem; line-height: 1.5; margin: 0;
}
.signal-text.bits {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: .78rem; letter-spacing: .06em; line-height: 1.7;
}
"""

_SIGNAL_CSS = """
.stMainBlockContainer {max-width: 1180px; padding-top: 2.2rem;}
.project-masthead {
  color: inherit;
  background: #0F1A2B;
  border: 1px solid #24344D;
  border-top: 3px solid #22D3EE;
  border-radius: 0; padding: 1.2rem 1.4rem 1.3rem;
  margin-bottom: 1.1rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.project-masthead h1 {
  color: #E4ECF7; font-size: clamp(1.35rem, 2.6vw, 1.9rem);
  letter-spacing: .16em; text-transform: uppercase;
  font-weight: 600; line-height: 1.2; margin: 0; padding: 0 0 0.5rem;
}
.project-masthead p {color: #8FA6C4; margin: 0; font-size: .85rem; letter-spacing: .02em;}
.project-masthead p::before {content: "// "; color: #22D3EE;}
.st-key-recon_titles {margin-bottom: -0.5rem;}
.st-key-recon_titles p {font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: #9FB6D4;}
.st-key-recon_bodies [data-testid="stImage"] img {
  box-sizing: border-box; border-radius: 0;
  border: 1px solid #2C3F5C;
}
.failed {color: #FF6B6B; background: rgba(255, 107, 107, 0.14); padding: 0 1px;}
.flipped {color: #FF6B6B; font-weight: 700; background: rgba(255, 107, 107, 0.18);}
.signal-text {
  white-space: pre-wrap; overflow-wrap: anywhere; overflow: auto;
  max-height: 17rem; min-height: 3rem; padding: .7rem .85rem;
  border: 1px solid #2C3F5C; border-left: 3px solid #22D3EE;
  background: #0B1220; color: #D8E4F4;
  border-radius: 0; line-height: 1.55; margin: 0;
}
.signal-text.bits {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: .78rem; letter-spacing: .08em; line-height: 1.8;
}
[data-testid="stDataFrame"] {border: 1px solid #2C3F5C;}
h1, h2, h3 {letter-spacing: .01em;}
"""

_LAB_MASTHEAD = """
<header class="project-masthead">
  <h1>Information Theory Lab</h1>
  <p>Send text or an image through a noisy channel and compare what each receiver reconstructs.</p>
</header>
"""

_SIGNAL_MASTHEAD = """
<header class="project-masthead">
  <h1>Source Coding / AWGN / Hamming (7,4)</h1>
  <p>transmit &middot; corrupt &middot; correct &middot; compare receivers</p>
</header>
"""

THEMES: dict[str, Theme] = {
    "lab": Theme("lab", "Lab", _LAB_MASTHEAD, _LAB_CSS),
    "signal": Theme("signal", "Signal", _SIGNAL_MASTHEAD, _SIGNAL_CSS),
}
DEFAULT_THEME = "lab"


def current() -> Theme:
    """The theme this build runs with. Unset or unknown names fall back to lab."""
    return THEMES.get(os.environ.get("IT_THEME", DEFAULT_THEME).strip().lower(), THEMES[DEFAULT_THEME])


def apply(theme: Theme) -> None:
    """Inject the theme's stylesheet and masthead. No logic lives here."""
    st.html(f"<style>{theme.css}</style>{theme.masthead}")
