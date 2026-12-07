"""Visual layer for the dashboard.

The transmission logic lives in ``infotheory/`` and the page structure lives in
``app.py``; neither changes when the look changes. This module holds the
stylesheet and the masthead, so the design can be revised in one place.

The palette is also pinned in ``.streamlit/config.toml`` so Streamlit's own
widgets match: paper white, ink text, a single deep teal accent.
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


_CSS = """
/* ---------- page frame: no Streamlit chrome, one column ---------- */
[data-testid="stHeader"] {background: transparent; height: 0;}
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], #MainMenu {display: none !important;}
.stMainBlockContainer {
  max-width: 1040px; padding-top: 2.6rem; padding-bottom: 6rem;
}
.block-container {padding-bottom: 6rem;}

/* ---------- masthead: kicker, display title, lede, heavy rule ---------- */
.masthead {margin: 0 0 2.4rem; padding: 0 0 1.05rem; border-bottom: 2px solid #10262E;}
.masthead .kicker {
  margin: 0 0 .75rem; font-size: .68rem; font-weight: 700;
  letter-spacing: .22em; text-transform: uppercase; color: #1F6F7A;
}
.masthead h1 {
  margin: 0 0 .5rem; padding: 0;
  font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: clamp(2.1rem, 4vw, 3rem); font-weight: 600;
  letter-spacing: -.018em; line-height: 1.02; color: #10262E;
}
.masthead .lede {margin: 0; max-width: 46rem; font-size: 1.02rem; line-height: 1.55; color: #4A626A;}

/* ---------- section heads: serif chapter with a hairline ---------- */
.stMainBlockContainer h2 {
  margin: 2.4rem 0 1.05rem; padding: 0 0 .55rem;
  border-bottom: 1px solid #E2E8E9;
  font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 1.55rem; font-weight: 600; letter-spacing: -.008em; line-height: 1.2; color: #10262E;
}
/* ---------- block heads: small caps accent, clearly below the chapter ---------- */
.stMainBlockContainer h3 {
  margin: 2rem 0 .6rem; padding: 0;
  font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase;
  color: #1F6F7A;
}
.stMainBlockContainer p, .stMainBlockContainer li {line-height: 1.62;}
[data-testid="stCaptionContainer"], .stCaption, small {
  font-size: .82rem; line-height: 1.5; color: #5C6F76;
}
[data-testid="stCaptionContainer"] {margin-top: .45rem;}

/* ---------- numbers ---------- */
[data-testid="stMetric"] {
  background: #FBFCFC; border: 1px solid #E7ECEC; border-radius: 6px;
  padding: .6rem .8rem .55rem;
}
[data-testid="stMetricValue"] {
  font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 1.75rem; font-weight: 600; color: #10262E;
}
[data-testid="stMetricLabel"] p {
  font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #5C6F76;
}

/* ---------- controls ---------- */
[data-testid="stForm"] {
  border: 1px solid #E2E8E9; border-radius: 10px; background: #FCFDFD;
  padding: 1.15rem 1.25rem .35rem;
}
[data-testid="stWidgetLabel"] p {
  font-size: .84rem; font-weight: 600; letter-spacing: .01em; color: #3C5560;
}
.stButton > button {
  border-radius: 6px; font-weight: 600; letter-spacing: .01em;
  padding: .45rem 1.2rem; border: 1px solid #1F6F7A;
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: #1F6F7A; color: #FFFFFF;
}
[data-testid="stExpander"] {border: 1px solid #E2E8E9; border-radius: 8px; background: #FFFFFF;}
[data-testid="stExpander"] summary {font-weight: 600; letter-spacing: .005em; color: #10262E;}

/* ---------- data ---------- */
[data-testid="stDataFrame"] {border: 1px solid #E2E8E9; border-radius: 8px;}
.st-key-recon_titles {margin-bottom: -.35rem;}
.st-key-recon_titles p {
  font-size: .72rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: #5C6F76;
}
.st-key-recon_bodies [data-testid="stImage"] img {
  box-sizing: border-box; border-radius: 4px; border: 1px solid #DCE3E4;
}

/* ---------- text and bit panels ---------- */
.signal-text {
  white-space: pre-wrap; overflow-wrap: anywhere; overflow: auto;
  max-width: 100%; max-height: 17rem; min-height: 3rem; padding: .8rem .95rem;
  border: 1px solid #E2E8E9; border-left: 3px solid #1F6F7A;
  background: #FBFCFC; border-radius: 4px; line-height: 1.6; margin: 0;
  unicode-bidi: plaintext; text-align: start;
}
.signal-text.bits {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .78rem; letter-spacing: .07em; line-height: 1.85;
  text-align: left; unicode-bidi: normal;
}
.failed {color: #B3261E; background: rgba(179, 38, 30, .09); border-radius: 2px; padding: 0 1px;}
.flipped {color: #B3261E; font-weight: 700; background: rgba(179, 38, 30, .12); border-radius: 2px;}
"""

_MASTHEAD = """
<header class="masthead">
  <p class="kicker">Information Theory &middot; Transmission Chain</p>
  <h1>Information Theory Lab</h1>
  <p class="lede">Send text or an image through a noisy channel and compare what each receiver reconstructs.</p>
</header>
"""

THEMES: dict[str, Theme] = {
    "lab": Theme("lab", "Lab", _MASTHEAD, _CSS),
}
DEFAULT_THEME = "lab"


def current() -> Theme:
    """The theme this build runs with."""
    return THEMES.get(os.environ.get("IT_THEME", DEFAULT_THEME).strip().lower(), THEMES[DEFAULT_THEME])


def apply(theme: Theme) -> None:
    """Inject the theme's stylesheet and masthead. No logic lives here."""
    st.html(f"<style>{theme.css}</style>{theme.masthead}")
