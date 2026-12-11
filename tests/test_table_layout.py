"""Every table the dashboard draws must line up: one header per column, one centre per column."""

import re
import unittest
from pathlib import Path

from infotheory import jpeg_entropy as J
from infotheory.prefix import build_huffman_tree
from infotheory.text_codec import shannon_fano_tree
from views import html as H


def _headers(markup: str) -> list[str]:
    head = re.search(r"<thead>(.*?)</thead>", markup, re.S)
    return [re.sub(r"<[^>]+>", "", cell).strip()
            for cell in re.findall(r"<th[^>]*>(.*?)</th>", head.group(1), re.S)]


def _header_classes(markup: str) -> list[str]:
    head = re.search(r"<thead>(.*?)</thead>", markup, re.S)
    return ["num" if 'class="num"' in tag else ""
            for tag in re.findall(r"<th[^>]*>", head.group(1))]


def _column_classes(markup: str) -> list[list[str]]:
    """The class list of every cell, column by column."""
    body = re.search(r"<tbody>(.*?)</tbody>", markup, re.S).group(1)
    columns: list[list[str]] = []
    for row in re.findall(r"<tr>(.*?)</tr>", body, re.S):
        for index, (classes, _text) in enumerate(
                re.findall(r'<td class="([^"]*)">(.*?)</td>', row, re.S)):
            while len(columns) <= index:
                columns.append([])
            columns[index].append(classes)
    return columns


def _check(test, markup: str, name: str) -> None:
    headers = _headers(markup)
    header_classes = _header_classes(markup)
    columns = _column_classes(markup)

    named = [header for header in headers if header]
    test.assertEqual(len(named), len(set(named)), f"{name}: two columns share a header name")

    head = re.search(r"<thead>(.*?)</thead>", markup, re.S).group(1)
    if "colspan" in head or "rowspan" in head:
        # A grouped header names levels, not columns, so only the names are checked.
        return
    test.assertEqual(len(headers), len(header_classes), f"{name}: header count")

    for index, header in enumerate(headers):
        cells = columns[index] if index < len(columns) else []
        numeric = [("num" in classes.split()) for classes in cells]
        if header_classes[index] == "num":
            test.assertTrue(all(numeric), f"{name}: '{header}' is a number header but a cell is not")
        else:
            test.assertFalse(any(numeric), f"{name}: '{header}' has a number cell")
        # Every cell in a column shares the same alignment.
        alignments = {"num" if "num" in classes.split() else "plain" for classes in cells}
        test.assertEqual(len(alignments), 1, f"{name}: '{header}' mixes alignments")

    stylesheet = (Path(__file__).resolve().parents[1] / "theme.py").read_text()
    test.assertIn("table.sf td.num, table.freq td.num {text-align: center;", stylesheet)
    test.assertIn("table.sf th.num, table.freq th.num {text-align: center;}", stylesheet)


class TableLayoutTests(unittest.TestCase):
    def test_huffman_symbol_table(self):
        trace = J.decode_block_trace("110100000010011010", component=0, previous_dc=0)
        from views.image_tab import huffman_symbol_table
        _check(self, huffman_symbol_table(trace), "huffman symbols")

    def test_ac_run_table(self):
        trace = J.decode_block_trace("110100000010011010", component=0, previous_dc=0)
        from views.image_tab import ac_run_table
        _check(self, ac_run_table(trace), "ac run")

    def test_frequency_table(self):
        rows = [(1, "a", 3, 0.6, 0.74, "0"), (2, "b", 2, 0.4, 1.32, "1")]
        _check(self, H.frequency_table(rows), "frequency")

    def test_shannon_fano_table(self):
        counts = {"A": 6, "B": 5, "C": 5, "D": 3, "E": 1}
        _check(self, H.shannon_fano_table(shannon_fano_tree(counts), counts, 20), "shannon-fano")

    def test_split_steps_table(self):
        counts = {"A": 6, "B": 5, "C": 5, "D": 3, "E": 1}
        _check(self, H.split_steps_table(shannon_fano_tree(counts).splits, 20), "splits")

    def test_huffman_code_table(self):
        counts = {"A": 6, "B": 5, "C": 5, "D": 3, "E": 1}
        _check(self, H.huffman_code_table(build_huffman_tree(counts), counts, 20), "huffman code")

    def test_code_and_step_tables(self):
        rows = [("00", "A", 0.6), ("11", "B", 0.4)]
        _check(self, H.code_to_symbol_table(rows), "code to symbol")
        steps = [(1, 0, "00", "A", "A"), (2, 2, "11", "B", "AB")]
        _check(self, H.decode_steps_table(steps), "decode steps")

    def test_channel_sample_table(self):
        rows = [["1", ("0", "code"), ("+1.000", "code"), ("-0.200", "code"),
                 ("+0.800", "code"), ("0", "code"), ("same", "ok")]]
        _check(self, H.data_table(
            ["Symbol", "Bit sent", "Symbol x", "Noise n", "Received y = x + n", "Bit decided",
             "Outcome"], rows), "channel samples")

    def test_blocks_table_with_a_list_of_blocks(self):
        rows = [["One error in the block", "12, 14, 35 · 3 blocks", ("correctable", "ok")],
                ["More than one error in the block", "none · 0 blocks",
                 ("not detectable, so it miscorrects", "bad")]]
        _check(self, H.data_table(["Kind of block", "Blocks", "What the code does"], rows),
               "blocks")

    def test_comparison_table(self):
        rows = [["Original vs clean JPEG", ("6.2", "num"), ("40.1", "num")],
                ["Clean vs direct", ("12.5", "num"), ("37.0", "num")]]
        _check(self, H.data_table(["Comparison", "RGB MSE", "PSNR (dB)"], rows), "comparison")


if __name__ == "__main__":
    unittest.main()
