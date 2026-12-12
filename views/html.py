"""HTML building blocks for the dashboard: tables, drawings and zoomable images.

Streamlit drops inline SVG, so every drawing here is built from positioned
boxes: the three Hamming circles are border-radius discs, and the Huffman merge
diagram is a set of one-pixel rules. Nothing in this module decides a number;
it only lays out values the engine computed.
"""

from __future__ import annotations

import base64
import re
from html import escape
from io import BytesIO
from math import log2

import numpy as np
import streamlit as st
from PIL import Image

WHITESPACE_GLYPHS = {" ": "␣", "\n": "↵", "\r": "␍", "\t": "⇥", "\u00a0": "␣"}


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #
def _png_bytes(image, *, max_side: int) -> bytes:
    if isinstance(image, np.ndarray):
        array = np.clip(np.asarray(image), 0, 255).astype(np.uint8)
        picture = Image.fromarray(array)
    elif isinstance(image, Image.Image):
        picture = image
    else:
        picture = Image.open(BytesIO(image))
        picture.load()
    if max(picture.size) > max_side:
        scale = max_side / max(picture.size)
        size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
        picture = picture.resize(size, Image.LANCZOS)
    buffer = BytesIO()
    picture.convert("RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def zoomable(image, *, caption: str | None = None, max_side: int = 1400,
             width: int = 460, overlay: tuple[float, float, float, float] | None = None,
             alt: str = "") -> None:
    """Show an image that opens full size when clicked.

    ``overlay`` is a (left, top, width, height) box in percent of the image, used
    to mark the selected 8x8 block on the picture.
    """
    encoded = base64.b64encode(_png_bytes(image, max_side=max_side)).decode("ascii")
    mark = ""
    if overlay is not None:
        left, top, wide, high = overlay
        mark = (f'<span class="blkmark" style="left:{left:.4f}%;top:{top:.4f}%;'
                f'width:{wide:.4f}%;height:{high:.4f}%"></span>')
    st.html(
        f'<label class="zoomwrap" style="max-width:{width}px">'
        f'<input type="checkbox" aria-label="Zoom image">'
        f'<img src="data:image/png;base64,{encoded}" alt="{escape(alt)}">'
        f'{mark}<span class="zoomhint">click to enlarge</span></label>'
    )
    if caption:
        st.caption(caption)


# --------------------------------------------------------------------------- #
# small value tables
# --------------------------------------------------------------------------- #
def symbol_glyph(symbol: str) -> str:
    """Render one character so spaces and line breaks stay visible."""
    return "".join(WHITESPACE_GLYPHS.get(character, escape(character)) for character in symbol)


def matrix_grid(values, *, caption: str | None = None, digits: int = 0,
                highlight: tuple[int, int] | None = None, small: bool = False) -> str:
    """An 8x8 number grid as an HTML table body fragment."""
    array = np.asarray(values)
    rows = []
    for row_index, row in enumerate(array):
        cells = []
        for column_index, value in enumerate(row):
            mark = " class=\"dc\"" if highlight == (row_index, column_index) else ""
            text = f"{value:.{digits}f}"
            if text.startswith("-") and float(text) == 0.0:
                text = text[1:]
            cells.append(f"<td{mark}>{text}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    body = "".join(rows)
    size = " small" if small else ""
    return f'<table class="grid{size}"><tbody>{body}</tbody></table>'


def grid_block(values, *, title: str | None = None, digits: int = 0,
               highlight: tuple[int, int] | None = None, note: str | None = None,
               small: bool = False) -> None:
    """Show one 8x8 grid with a small heading above it."""
    parts = []
    if title:
        parts.append(f'<p class="gridtitle">{escape(title)}</p>')
    parts.append(matrix_grid(values, digits=digits, highlight=highlight, small=small))
    if note:
        parts.append(f'<p class="gridnote">{escape(note)}</p>')
    st.html("".join(parts))


def bit_groups(bits: str, *, marked=(), limit: int = 240, groups_of: int = 8) -> str:
    """Bits in groups of eight, with marked positions highlighted."""
    window = bits[:limit]
    marks = set(marked)
    chunks = []
    for start in range(0, len(window), groups_of):
        chunk = window[start:start + groups_of]
        chunks.append("".join(
            f'<span class="flipped">{bit}</span>' if start + offset in marks else bit
            for offset, bit in enumerate(chunk)))
    return f'<pre class="signal-text bits" dir="ltr">{" ".join(chunks)}</pre>'


def text_panel(text: str, *, reference: str | None = None, limit: int = 4096) -> str:
    """A preformatted text panel, optionally marking characters that changed."""
    from difflib import SequenceMatcher

    preview = text[:limit]
    if reference is None:
        body = escape(preview)
    else:
        matcher = SequenceMatcher(None, reference[:len(preview)], preview, autojunk=False)
        pieces = []
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            chunk = escape(preview[j1:j2])
            if not chunk:
                continue
            if tag in ("replace", "insert"):
                pieces.append(f'<span class="failed">{chunk}</span>')
            else:
                pieces.append(chunk)
        body = "".join(pieces)
    return f'<pre class="signal-text" dir="auto"><span>{body}</span></pre>'


# --------------------------------------------------------------------------- #
# Shannon-Fano table, in the layout of lecture 3 slide 20
# --------------------------------------------------------------------------- #
def shannon_fano_table(tree, counts: dict[str, int], total: int) -> str:
    """The coding table: length, self-information, symbol, probability, steps, code."""
    levels = tree.level_count
    head = (
        '<table class="sf"><thead>'
        '<tr><th rowspan="2" class="num">approx<br>length</th>'
        '<th rowspan="2" class="num">I<sub>i</sub><br>(bits)</th>'
        '<th rowspan="2">Symb.<br>m<sub>i</sub></th>'
        '<th rowspan="2" class="num">Prob.<br>p<sub>i</sub></th>'
        f'<th colspan="{max(levels, 1)}">Coding Steps</th>'
        '<th rowspan="2">Codeword</th></tr><tr>'
        + "".join(f"<th>{level}</th>" for level in range(1, max(levels, 1) + 1))
        + "</tr></thead><tbody>"
    )

    # A rule across the symbol columns marks the end of every group holding
    # more than one symbol, which is where the reader's eye needs the break.
    rule_rows = {group.end - 1 for group in tree.groups if group.end - group.start > 1}

    rows = []
    for index, symbol in enumerate(tree.symbols):
        steps = tree.steps(index)
        word = tree.word(index)
        probability = counts[symbol] / total
        cells = []
        for level in range(1, levels + 1):
            bit = steps[level - 1] if level <= len(steps) else ""
            classes = ["step"]
            for group in tree.groups_at(level):
                if group.start <= index < group.end:
                    if group.start == index:
                        classes.append("grp-top")
                    if group.end - 1 == index:
                        classes.append("grp-bottom")
                    if group.start == index:
                        classes.append("grp-left")
                    if group.end - 1 == index:
                        classes.append("grp-right")
                    break
            cells.append(f'<td class="{" ".join(classes)}">{bit}</td>')
        if levels == 0:
            cells.append('<td class="step">0</td>')
        rule = " rule" if index in rule_rows else ""
        rows.append(
            f'<tr><td class="num{rule}">{len(word)}</td>'
            f'<td class="num{rule}">{log2(1 / probability):.2f}</td>'
            f'<td class="sym{rule}">{symbol_glyph(symbol)}</td>'
            f'<td class="num{rule}">{probability:.4f}</td>'
            + "".join(cells)
            + f'<td class="code">{word}</td></tr>')
    return head + "".join(rows) + "</tbody></table>"


def frequency_table(rows) -> str:
    """The frequency table: rank, symbol, count, probability, self-information, code."""
    head = ('<table class="freq"><thead><tr><th class="num">#</th><th>Symbol</th>'
            '<th class="num">Count</th><th class="num">p<sub>i</sub></th>'
            '<th class="num">I<sub>i</sub> (bits)</th><th>Codeword</th></tr></thead><tbody>')
    body = "".join(
        f'<tr><td class="num">{rank}</td><td class="sym">{symbol_glyph(symbol)}</td>'
        f'<td class="num">{count}</td><td class="num">{probability:.4f}</td>'
        f'<td class="num">{information:.2f}</td><td class="code">{word}</td></tr>'
        for rank, symbol, count, probability, information, word in rows)
    return head + body + "</tbody></table>"


def _node_name(node, leaf_count: int) -> str:
    """A leaf by its symbol, a merged node by the number of its merge."""
    if node.is_leaf:
        return symbol_glyph(node.symbol)
    return f"merge {node.order - leaf_count + 1}"


def huffman_column(counts: dict[str, int], total: int) -> str:
    """The column the merge starts from: every symbol, most probable first."""
    ordered = sorted(counts, key=lambda symbol: (-counts[symbol], symbol))
    parts = " · ".join(f"{symbol_glyph(symbol)} {counts[symbol] / total:.4f}"
                       for symbol in ordered)
    return f'<p class="vennlegend mono" dir="auto">{parts}</p>'


def huffman_merge_table(steps, *, leaf_count: int, total: int,
                        limit: int | None = None) -> str:
    """The course's merging table: the two selected entries and the column after.

    ``steps`` are the merge records of ``infotheory.prefix.huffman_merges``, so
    every name, probability and column in the table is the one the builder used.
    """
    head = ('<table class="freq merge"><colgroup><col style="width:7%"><col style="width:13%">'
            '<col style="width:13%"><col style="width:13%"><col style="width:8%">'
            '<col style="width:46%"></colgroup>'
            '<thead><tr><th class="num">Step</th><th>First selected</th>'
            '<th>Second selected</th><th>New node</th><th class="num">p</th>'
            '<th>The column after the merge, most probable first</th></tr></thead><tbody>')
    shown = steps if limit is None else steps[:limit]
    rows = []
    for step in shown:
        column = " · ".join(f"{_node_name(node, leaf_count)} {node.weight / total:.4f}"
                            for node in step.column)
        rows.append(
            f'<tr><td class="num">{step.step}</td>'
            f'<td>{_node_name(step.upper, leaf_count)}</td>'
            f'<td>{_node_name(step.lower, leaf_count)}</td>'
            f'<td>{_node_name(step.parent, leaf_count)}</td>'
            f'<td class="num">{step.parent.weight / total:.4f}</td>'
            f'<td class="code" dir="auto">{column}</td></tr>')
    tail = ""
    if limit is not None and len(steps) > limit:
        tail = (f'<tr><td colspan="6" class="gridnote">{len(steps) - limit} more merges '
                'follow the same rule.</td></tr>')
    return head + "".join(rows) + tail + "</tbody></table>"


def huffman_code_table(root, counts: dict[str, int], total: int) -> str:
    """Symbol, probability, code word and length, beside the tree."""
    head = ('<table class="freq"><thead><tr><th>Symbol</th><th class="num">p<sub>i</sub></th>'
            '<th>Codeword</th><th class="num">Length</th></tr></thead><tbody>')
    leaves = sorted(root.leaves(), key=lambda pair: (-counts[pair[0]], pair[1]))
    body = "".join(
        f'<tr><td class="sym">{symbol_glyph(symbol)}</td>'
        f'<td class="num">{counts[symbol] / total:.4f}</td>'
        f'<td class="code">{word}</td><td class="num">{len(word)}</td></tr>'
        for symbol, word in leaves)
    return head + body + "</tbody></table>"


# --------------------------------------------------------------------------- #
# Huffman merge diagram, in the layout of lectures 6-7 slide 20
# --------------------------------------------------------------------------- #
ROW = 30
GAP = 82
LABEL_WIDTH = 168


def _place(root, row: int = ROW, leaf_order=None):
    """Give every node a drawing position: symbols on the left, merges to the right.

    ``leaf_order`` fixes the order of the symbol column, which the dashboard
    takes from the frequency table so the drawing reads like the written
    column: most probable at the top. Two merges can fall on the same point when
    their children sit at the same heights, so a merge that would land on an
    occupied spot is moved down and to the right until it is clear. Nothing is
    ever drawn on top of anything else, which keeps each junction readable.
    """
    leaves = _leaves_in_order(root) if leaf_order is None else list(leaf_order)

    position = {}
    for index, node in enumerate(leaves):
        position[id(node)] = (0.0, float(index * row))

    # One merge per column, in the order the merges happen: two brackets can
    # then never share a column, however close their midpoints are.
    for step, node in enumerate(sorted(_internal(root), key=lambda item: item.order), start=1):
        zero, one = node.children()
        x = step * GAP
        y = (position[id(zero)][1] + position[id(one)][1]) / 2
        position[id(node)] = (x, y)
    return leaves, position


def _all_leaves(root):
    """Every leaf of the tree, in no particular order."""
    pending, found = [root], []
    while pending:
        node = pending.pop()
        if node.is_leaf:
            found.append(node)
        else:
            pending.extend(child for child in node.children() if child is not None)
    return found


def _leaves_in_order(root):
    """The leaves in the order the tree joins them, so no two wires cross.

    Reading the tree left to right puts the two children of every merge next
    to each other, which is what makes each junction's 0 and 1 unambiguous.
    """
    found = []
    pending = [root]
    while pending:
        node = pending.pop()
        if node.is_leaf:
            found.append(node)
            continue
        pending.append(node.one)
        pending.append(node.zero)
    return found


def _internal(root):
    pending, found = [root], []
    while pending:
        node = pending.pop()
        if node.is_leaf:
            continue
        found.append(node)
        pending.extend(child for child in node.children() if child is not None)
    return found


def huffman_tree_html(root, counts: dict[str, int], total: int, *, row: int = ROW) -> str:
    """Draw the merge table the way the written solutions draw it.

    The symbols sit in one column on the left with their probabilities, most
    probable at the top, one row each. Each merge is a bracket to the right of
    the two rows it joins: a horizontal from each row, the 0 on the upper row
    and the 1 on the lower, the two joined by a vertical, and the merged total
    written at the junction. A merged total becomes a row of its own, so a later
    merge reaches it with another horizontal, and the vertical join is dashed
    whenever a merged total feeds a later merge, which is how a codeword is read
    back from the final 1 to the symbols.
    """
    if root.is_leaf:
        probability = counts[root.symbol] / total
        return (f'<div class="huff single"><span class="leaf"><span class="sym">'
                f'{symbol_glyph(root.symbol)}</span> p = {probability:.4f}</span>'
                f'<span class="bits">0</span></div>')

    column = sorted(_all_leaves(root), key=lambda node: (-counts[node.symbol], node.symbol))
    leaves, position = _place(root, row, leaf_order=column)
    top = 16
    width = position[id(root)][0] + 120
    lowest = max([position[id(node)][1] for node in leaves]
                 + [position[id(node)][1] for node in _internal(root)])
    height = top + lowest + 34
    parts = []

    def px(value):
        return value + LABEL_WIDTH

    for node in leaves:
        x, y = position[id(node)]
        probability = counts[node.symbol] / total
        parts.append(
            f'<span class="leaf" style="left:{px(x) - LABEL_WIDTH + 14}px;top:{y + top - 11}px;'
            f'width:{LABEL_WIDTH - 14}px">'
            f'<span class="sym">{symbol_glyph(node.symbol)}</span>'
            f'<span class="p">p = {probability:.4f}</span></span>')

    for node in _internal(root):
        x, y = position[id(node)]
        zero, one = node.children()
        junction = x - 34
        ys = [position[id(child)][1] + top for child in (zero, one)] + [y + top]
        for child, bit in ((zero, "0"), (one, "1")):
            child_x, child_y = position[id(child)]
            child_y += top
            parts.append(f'<span class="wire h" style="left:{px(child_x)}px;top:{child_y}px;'
                         f'width:{junction - child_x}px"></span>')
            parts.append(f'<span class="bits" style="left:{px(junction) - 22}px;'
                         f'top:{child_y - 9}px">{bit}</span>')
        parts.append(f'<span class="wire v{" dashed" if not (zero.is_leaf and one.is_leaf) else ""}" '
                     f'style="left:{px(junction)}px;top:{min(ys)}px;'
                     f'height:{max(ys) - min(ys)}px"></span>')
        parts.append(f'<span class="wire h" style="left:{px(junction)}px;top:{y + top}px;'
                     f'width:{x - junction}px"></span>')
        parts.append(f'<span class="total" style="left:{px(junction) + 3}px;'
                     f'top:{y + top - 17}px">{node.weight / total:.4f}</span>')

    return (f'<div class="huff" style="width:{LABEL_WIDTH + width}px;height:{height}px">'
            + "".join(parts) + "</div>")


# --------------------------------------------------------------------------- #
# Hamming circles, in the layout of lecture 9 slide 21
# --------------------------------------------------------------------------- #
RADIUS = 100
CENTRES = {"red": (-52.0, -30.0), "green": (52.0, -30.0), "blue": (0.0, 60.0)}
VALUE_POINTS = {
    "red-green-blue": (0.0, 4.0),
    "red-green": (0.0, -52.0),
    "red-blue": (-40.0, 38.0),
    "green-blue": (40.0, 38.0),
    "red": (-82.0, -30.0),
    "green": (82.0, -30.0),
    "blue": (0.0, 128.0),
}
REGION_NAMES = {
    "red": "red only", "green": "green only", "blue": "blue only",
    "red-green": "red + green", "red-blue": "red + blue",
    "green-blue": "green + blue", "red-green-blue": "all three",
}
# The three names sit clear of the circles, so no label covers a bit value.
CIRCLE_LABELS = {"red": (-122.0, -152.0), "green": (122.0, -152.0), "blue": (0.0, 196.0)}
OVERALL_POINT = (150.0, 128.0)

OX, OY = 196.0, 158.0


def hamming_venn_html(layout, *, title: str | None = None, flipped: int | None = None,
                      overall: int | None = None, codeword: str | None = None,
                      parity_only: bool = False) -> str:
    """Draw the three overlapping circles with the seven bit values inside.

    ``flipped`` is the one-based position the receiver changed; that bit is
    drawn in red. ``overall`` is the eighth bit of the extended code, drawn
    beside the circles because it covers the whole word, and ``codeword`` is the
    whole word printed beside the drawing, all eight bits when the code is
    (8,4). ``parity_only`` replaces the receiver's verdict and parity legend
    with the parity bits the encoder added, which is what the encoder shows.
    """
    from infotheory.hamming import REGION_BY_KEY

    flagged = layout.flagged_region
    parts = []
    for circle in ("red", "green", "blue"):
        x, y = CENTRES[circle]
        state = "odd" if layout.parities[circle] else "even"
        parts.append(
            f'<span class="circle {circle} {state}" style="left:{x + OX - RADIUS}px;'
            f'top:{y + OY - RADIUS}px;width:{2 * RADIUS}px;height:{2 * RADIUS}px"></span>')
    if flagged is not None:
        x, y = VALUE_POINTS[flagged.key]
        parts.append(f'<span class="flag" style="left:{x + OX - 26}px;top:{y + OY - 26}px"></span>')
    for region in layout.values:
        x, y = VALUE_POINTS[region]
        role = "parity" if region in ("red", "green", "blue") else "data"
        label = {"red": "p1", "green": "p2", "blue": "p4",
                 "red-green": "d1", "red-blue": "d2",
                 "green-blue": "d3", "red-green-blue": "d4"}[region]
        wrong = " wrong" if flipped == REGION_BY_KEY[region].position else ""
        parts.append(
            f'<span class="value {role}{wrong}" style="left:{x + OX}px;top:{y + OY}px">'
            f'{layout.values[region]}<em>{label}</em></span>')
    for circle, (x, y) in CIRCLE_LABELS.items():
        parts.append(f'<span class="cname {circle}" style="left:{x + OX}px;'
                     f'top:{y + OY}px">{circle}</span>')
    if overall is not None:
        x, y = OVERALL_POINT
        wrong = " wrong" if flipped == 8 else ""
        parts.append(
            f'<span class="value parity{wrong}" style="left:{x + OX}px;top:{y + OY}px">'
            f'{overall}<em>p8</em></span>')
        parts.append(f'<span class="cname" style="left:{x + OX}px;top:{y + OY + 40}px">'
                     f'total parity</span>')

    heading = f'<p class="gridtitle">{escape(title)}</p>' if title else ""
    if parity_only:
        added = [("p1", layout.parity_bits["red"]), ("p2", layout.parity_bits["green"]),
                 ("p4", layout.parity_bits["blue"])]
        if overall is not None:
            added.append(("p8", overall))
        bits = " · ".join(f"{name} {value}" for name, value in added)
        side = ('<p class="vennlegend">The parity bits the encoder added</p>'
                f'<p class="vennlegend mono">{escape(bits)}</p>')
    else:
        legend = " · ".join(
            f'<span class="{circle}">{circle}: parity '
            f'{"ERROR" if layout.parities[circle] else "OK"}</span>'
            for circle in ("red", "green", "blue"))
        verdict = ("no circle is odd, so the receiver reads no error"
                   if flagged is None
                   else f"the odd circles name the bit shared by {REGION_NAMES[flagged.key]}")
        side = (f'<p class="verdict">{escape(verdict)}</p>'
                f'<p class="vennlegend">{legend}</p>')
    # The encoder panel holds the parity bits alone: the code word it produced is
    # in the heading above the drawing, all eight bits of it.
    word = "" if parity_only else (
        f'<p class="vennlegend mono">{escape(layout.codeword if codeword is None else codeword)}</p>')
    return (heading
            + f'<div class="vennwrap"><div class="venn">{"".join(parts)}</div>'
            + f'<div class="vennside">{side}{word}</div></div>')


def zigzag_grid() -> str:
    """The 8x8 grid numbered 1 to 64 along the zigzag path (lecture 8 slide 13)."""
    from infotheory.image_codec import _Z

    order = np.zeros((8, 8), dtype=int)
    for step, (row, column) in enumerate(zip(*_Z), start=1):
        order[row, column] = step
    rows = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row_values) + "</tr>"
                   for row_values in order)
    return f'<table class="grid small"><tbody>{rows}</tbody></table>'


def pairs_table(pairs, words, *, limit: int = 24) -> str:
    """Run-length symbols with the Huffman codeword chosen for each."""
    head = ('<table class="freq"><thead><tr><th class="num">#</th><th class="num">Run</th>'
            '<th class="num">Coefficient</th><th>Codeword</th>'
            '<th class="num">Bits</th></tr></thead><tbody>')
    rows = []
    total = 0
    for index, ((count, value), word) in enumerate(zip(pairs, words)):
        if index >= limit:
            break
        total += count
        note = ""
        if total >= 64 and index == len(pairs) - 1:
            note = ' <span class="eob">end of block</span>'
        rows.append(f'<tr><td class="num">{index + 1}</td><td class="num">{count}</td>'
                    f'<td class="num">{value}</td><td class="code">{word}</td>'
                    f'<td class="num">{len(word)}{note}</td></tr>')
    hidden = len(pairs) - min(len(pairs), limit)
    tail = (f'<tr><td colspan="5" class="gridnote">{hidden} more runs in this block</td></tr>'
            if hidden > 0 else "")
    return head + "".join(rows) + tail + "</tbody></table>"


def _reads_as_prose(text) -> bool:
    """Whether a cell holds a sentence rather than a value.

    A heading over a sentence has to sit at the same end of the column as the
    sentence does, so these columns are left-aligned, heading included.
    """
    plain = re.sub(r"<[^>]+>", "", str(text)).strip()
    return len(plain.split()) >= 3 or len(plain) > 24


def _cells_of(row):
    return [cell if isinstance(cell, tuple) else (cell, "") for cell in row]


def data_table(headers, rows, *, table_class: str = "freq") -> str:
    """A plain table from (text, css class) cells.

    Every column is aligned one way, heading and values together: a number
    column is centred, a column of sentences is left-aligned, so no heading
    drifts away from the values it names. A cell keeps its own style class
    (code, ok, bad).
    """
    prose = [False] * len(headers)
    for row in rows:
        for index, (text, css) in enumerate(_cells_of(row)):
            if index >= len(prose) or {"code", "sym"} & set(css.split()):
                continue
            if _reads_as_prose(text):
                prose[index] = True

    head = "".join(
        f'<th{" class=\"prose\"" if prose[index] else ""}>{escape(str(header))}</th>'
        for index, header in enumerate(headers))
    body = []
    for row in rows:
        cells = []
        for index, (text, css) in enumerate(_cells_of(row)):
            # "num" only ever meant right-alignment, which the stylesheet now centres.
            classes = [name for name in css.split() if name != "num"]
            if index < len(prose) and prose[index]:
                classes.append("prose")
            cells.append(f'<td class="{" ".join(classes)}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table class="{table_class}"><thead><tr>{head}</tr></thead><tbody>'
            + "".join(body) + "</tbody></table>")


# --------------------------------------------------------------------------- #
# Shannon-Fano divisions and the decoder's code table
# --------------------------------------------------------------------------- #
def _split_group_cell(symbols, weight: int, total: int) -> str:
    """One side of a division: its symbols, then its count and its probability."""
    glyphs = " ".join(symbol_glyph(symbol) for symbol in symbols)
    probability = weight / total if total else 0.0
    return (f'<td class="sym joins prose">{glyphs} '
            f'<span class="num">({weight} · {probability:.4f})</span></td>')


def split_steps_table(splits, total: int) -> str:
    """Every division of the Shannon-Fano construction, in the order it happens."""
    head = ('<table class="freq"><thead><tr><th class="num">Step</th>'
            '<th class="prose">Group divided</th>'
            '<th class="prose">Upper group, bit 0</th>'
            '<th class="prose">Lower group, bit 1</th></tr></thead><tbody>')
    rows = []
    for step in splits:
        rows.append(
            f'<tr><td class="num">{step.number}</td>'
            + _split_group_cell(step.symbols, step.weight, total)
            + _split_group_cell(step.upper_symbols, step.upper_weight, total)
            + _split_group_cell(step.lower_symbols, step.lower_weight, total)
            + "</tr>")
    return head + "".join(rows) + "</tbody></table>"


def coefficient_row(values) -> str:
    """A run of coefficients that wraps instead of running off the page."""
    cells = []
    for index, value in enumerate(values, start=1):
        classes = ["coeff"]
        if not int(value):
            classes.append("zero")
        if index % 8 == 0:
            classes.append("sep")
        cells.append(f'<span class="{" ".join(classes)}">{int(value)}</span>')
    return f'<div class="coeffs">{"".join(cells)}</div>'


def token_row(tokens) -> str:
    """A short list of words (symbols, codes) laid out as chips that wrap."""
    cells = "".join(f'<span class="token">{escape(str(token))}</span>' for token in tokens)
    return f'<div class="tokens">{cells}</div>'


def code_to_symbol_table(rows) -> str:
    """The decoder's table: the code first, the symbol it stands for second."""
    head = ('<table class="freq"><thead><tr><th>Code</th><th>Symbol</th>'
            '<th class="num">Length</th><th class="num">p<sub>i</sub></th></tr></thead><tbody>')
    body = "".join(
        f'<tr><td class="code">{escape(code)}</td><td class="sym">{symbol_glyph(symbol)}</td>'
        f'<td class="num">{len(code)}</td><td class="num">{probability:.4f}</td></tr>'
        for code, symbol, probability in rows)
    return head + body + "</tbody></table>"


def decode_steps_table(rows) -> str:
    """One row per codeword the decoder read: where it started, what it read, what it gave."""
    head = ('<table class="freq"><thead><tr><th class="num">#</th><th class="num">From bit</th>'
            '<th>Code read</th><th>Symbol</th><th>Text so far</th></tr></thead><tbody>')
    body = "".join(
        f'<tr><td class="num">{number}</td><td class="num">{start + 1}</td>'
        f'<td class="code">{escape(code)}</td><td class="sym">{symbol_glyph(symbol)}</td>'
        f'<td class="sym">{escape(text)}</td></tr>'
        for number, start, code, symbol, text in rows)
    return head + body + "</tbody></table>"
