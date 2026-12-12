"""Visual layer for the dashboard.

The transmission logic lives in ``infotheory/`` and the page structure lives in
``app.py``; neither changes when the look changes. This module holds the
stylesheet and the masthead, so the design can be revised in one place.

The palette is also pinned in ``.streamlit/config.toml`` so Streamlit's own
widgets match: paper white, ink text, a single deep teal accent.
"""

from __future__ import annotations

import streamlit as st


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
[class*="st-key-recon_titles"] {margin-bottom: -.35rem;}
[class*="st-key-recon_titles"] p {
  font-size: .72rem; font-weight: 700; letter-spacing: .1em;
  text-transform: uppercase; color: #5C6F76;
}
[class*="st-key-recon_bodies"] [data-testid="stImage"] img {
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

/* ---------- drawings: tables from the lectures ---------- */
.tablewrap {overflow-x: auto; margin: .2rem 0 .4rem;}
table.sf, table.freq {
  border-collapse: separate; border-spacing: 0; width: 100%;
  font-size: .86rem; font-variant-numeric: tabular-nums; background: #FFFFFF;
}
table.sf th, table.freq th {
  font-size: .72rem; font-weight: 700; letter-spacing: .06em;
  color: #5C6F76; padding: .35rem .45rem; border-bottom: 1px solid #B9C6C9; white-space: nowrap;
}
table.sf td, table.freq td {padding: .26rem .45rem; text-align: center; border-bottom: 1px solid #EDF1F1;}
table.sf td.num, table.freq td.num {text-align: center; font-variant-numeric: tabular-nums;}
table.freq.merge {table-layout: fixed;}
table.sf th.num, table.freq th.num {text-align: center;}
table.sf td.sym, table.freq td.sym {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .9rem;
}
table.sf td.prose, table.freq td.prose {text-align: left; white-space: normal; line-height: 1.6;}
table.sf th.prose, table.freq th.prose {text-align: left;}
table.freq td.joins {white-space: normal; text-align: left; line-height: 1.6; min-width: 12rem;}
table.sf td.code, table.freq td.code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  letter-spacing: .08em; color: #10262E;
}
table.sf td.step {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  color: #10262E; min-width: 1.6rem;
}
table.sf td.grp-left {border-left: 1px solid #10262E;}
table.sf td.grp-right {border-right: 1px solid #10262E;}
table.sf td.grp-top {border-top: 1px solid #10262E;}
table.sf td.grp-bottom {border-bottom: 1px solid #10262E;}
table.sf td.rule, table.freq td.rule {border-bottom: 1px solid #10262E;}
.coeffs, .tokens {
  display: flex; flex-wrap: wrap; gap: 1px 3px; align-items: baseline;
  background: #F4F7F7; border-left: 2px solid #1F6F7A; border-radius: 2px;
  padding: .42rem .55rem; margin: .15rem 0 .35rem;
}
.coeffs span {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .78rem; min-width: 2.05rem; text-align: right; color: #10262E;
}
.coeffs span.zero {color: #A9B7BB;}
.coeffs span.sep {border-right: 1px solid #D5DFDF; margin-right: .1rem; padding-right: .3rem;}
.tokens span {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .82rem; color: #10262E; padding: .05rem .3rem; background: #FFFFFF;
  border: 1px solid #E1E8E8; border-radius: 3px;
}
.eob {color: #1F6F7A; font-size: .72rem; letter-spacing: .04em; text-transform: uppercase;}
.ok {color: #1F6F7A; font-weight: 600;}
.bad {color: #B3261E; font-weight: 600;}

/* ---------- 8x8 number grids ---------- */
table.grid {
  border-collapse: collapse; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .74rem; font-variant-numeric: tabular-nums; margin: .1rem 0 .3rem;
}
table.grid td {
  border: 1px solid #EDF1F1; padding: .16rem .3rem; text-align: right; min-width: 1.9rem;
  color: #22343B;
}
table.grid td.dc {background: #EAF3F4; color: #10262E; font-weight: 700;}
table.grid.small {font-size: .66rem;}
table.grid.small td {padding: .1rem .2rem; min-width: 1.4rem; text-align: center; color: #5C6F76;}
.gridtitle {
  margin: .1rem 0 .25rem; font-size: .7rem; font-weight: 700; letter-spacing: .09em;
  text-transform: uppercase; color: #5C6F76;
}
.gridnote {margin: .1rem 0 .6rem; font-size: .76rem; color: #5C6F76;}

/* ---------- Huffman merge diagram ---------- */
.huff {position: relative; margin: .2rem 0 .6rem;}
.huff .wire {position: absolute; background: #9FB3B8;}
.huff .wire.h {height: 1px;}
.huff .wire.v {width: 1px;}
.huff .wire.v.dashed {background: none; border-left: 1px dashed #9FB3B8; width: 0;}
.huff .leaf {
  position: absolute; text-align: right; font-size: .72rem; color: #3C5560;
  white-space: nowrap; line-height: 1.35;
}
.huff .leaf .sym {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #10262E;}
.huff .leaf .p {color: #5C6F76; margin-left: .35rem;}
.huff .bits {
  position: absolute; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .68rem; color: #1F6F7A; font-weight: 700; text-align: right; width: 1rem;
  background: #FFFFFF; line-height: 1.1; z-index: 2;
}
.huff .total {
  position: absolute; font-size: .66rem; color: #B3261E; font-weight: 600;
  background: #FFFFFF; padding: 0 .1rem; line-height: 1.15; z-index: 2; white-space: nowrap;
}
.huff.single {display: flex; align-items: center; gap: .5rem; height: 2rem;}
.huff.single .leaf {position: static; text-align: left;}

/* ---------- Hamming circles ---------- */
.vennwrap {display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap; margin: .2rem 0 .5rem;}
.venn {position: relative; width: 384px; height: 400px; flex: 0 0 auto;}
.venn .circle {position: absolute; border-radius: 50%; border: 2px solid; box-sizing: border-box; opacity: .95;}
.venn .circle.red {border-color: #C0392B;}
.venn .circle.green {border-color: #1E8449;}
.venn .circle.blue {border-color: #2C3E9A;}
.venn .circle.odd {border-width: 4px;}
.venn .flag {
  position: absolute; width: 52px; height: 52px; border-radius: 50%;
  background: rgba(179, 38, 30, .13); border: 1px dashed #B3261E;
}
.venn .value {
  position: absolute; transform: translate(-50%, -50%); text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 1.1rem; font-weight: 700; color: #10262E; line-height: 1.05;
}
.venn .value em {
  display: block; font-style: normal; font-size: .6rem; font-weight: 600;
  letter-spacing: .06em; color: #5C6F76; text-transform: uppercase;
}
.venn .value.parity {color: #1F6F7A;}
.venn .value.wrong {
  color: #FFFFFF; background: #B3261E; border-radius: 4px; padding: 0 .22rem;
  box-shadow: 0 0 0 3px rgba(179, 38, 30, .18);
}
.venn .value.wrong em {color: #FFD9D4;}
.venn .cname {
  position: absolute; transform: translate(-50%, -50%); font-size: .66rem;
  font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
}
.venn .cname.red {color: #C0392B;}
.venn .cname.green {color: #1E8449;}
.venn .cname.blue {color: #2C3E9A;}
.vennside {flex: 1 1 220px; min-width: 200px;}
.verdict {margin: 0 0 .5rem; font-size: .92rem; color: #10262E;}
.vennlegend {margin: 0 0 .3rem; font-size: .78rem; color: #5C6F76;}
.vennlegend.mono {font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; letter-spacing: .12em;}
.vennlegend .red {color: #C0392B; font-weight: 600;}
.vennlegend .green {color: #1E8449; font-weight: 600;}
.vennlegend .blue {color: #2C3E9A; font-weight: 600;}

/* ---------- click to enlarge ---------- */
.zoomwrap {
  display: block; position: relative; margin: .1rem 0 .2rem;
  border: 1px solid #E2E8E9; border-radius: 6px; background: #FFFFFF; padding: 4px;
}
.zoomwrap input {
  position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0;
  cursor: zoom-in; z-index: 3;
}
.zoomwrap input:checked {
  position: fixed; inset: 0; width: 100vw; height: 100vh; z-index: 990;
  background: rgba(16, 38, 46, .88); cursor: zoom-out;
}
.zoomwrap img {display: block; width: 100%; height: auto; border-radius: 3px;}
.zoomwrap input:checked ~ img {
  position: fixed; inset: 0; margin: auto; z-index: 991; pointer-events: none;
  width: auto; height: auto; min-width: min(70vw, 720px);
  max-width: 92vw; max-height: 86vh; background: #FFFFFF; padding: 8px;
  border-radius: 6px; box-shadow: 0 18px 50px rgba(0, 0, 0, .35);
}
.zoomhint {
  display: block; margin: 4px 0 0 2px; pointer-events: none;
  font-size: .64rem; letter-spacing: .08em; text-transform: uppercase; color: #5C7076;
}
.zoomwrap input:checked ~ .zoomhint {visibility: hidden;}
.blkmark {
  position: absolute; border: 3px solid #B3261E; box-sizing: border-box;
  background: rgba(179, 38, 30, .22); pointer-events: none; z-index: 2;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, .95);
}

"""

_MASTHEAD = """
<header class="masthead">
  <p class="kicker">Information Theory &middot; Transmission Chain</p>
  <h1>Information Theory Lab</h1>
  <p class="lede">Send text or an image through a noisy channel and compare what each receiver reconstructs.</p>
</header>
"""

def apply() -> None:
    """Inject the stylesheet and masthead. No simulation logic lives here."""
    st.html(f"<style>{_CSS}</style>{_MASTHEAD}")
