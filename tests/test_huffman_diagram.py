"""The Huffman merge diagram must draw the column, the brackets and the joins."""

import re
import unittest

from infotheory.prefix import build_huffman_codebook, build_huffman_tree
from views import html as H
from views.html import _internal, _place

SHEET = {"X1": 6, "X3": 5, "X5": 5, "X2": 3, "X4": 1}


class HuffmanDiagramTests(unittest.TestCase):
    def test_every_junction_gets_its_own_place(self):
        """Merges whose children sit at the same heights used to overlap."""
        frequencies = {"D": 7, "A": 2, "B": 2, "C": 2, "\u03c9": 1}
        root = build_huffman_tree(frequencies)
        _leaves, position = _place(root)
        points = [(round(position[id(node)][0]), round(position[id(node)][1]))
                  for node in _internal(root)]
        self.assertEqual(len(points), len(set(points)), f"junctions overlap: {points}")

    def test_no_two_nodes_share_a_place(self):
        """Leaves and junctions together occupy distinct points."""
        frequencies = {symbol: count for count, symbol in
                       enumerate([1, 1, 1, 1, 2, 3, 5], start=1)}
        root = build_huffman_tree(frequencies)
        leaves, position = _place(root)
        points = [(round(position[id(node)][0]), round(position[id(node)][1]))
                  for node in leaves]
        points += [(round(position[id(node)][0]), round(position[id(node)][1]))
                   for node in _internal(root)]
        self.assertEqual(len(points), len(set(points)))

    def test_the_code_itself_is_true_huffman(self):
        """The merged code is the one Huffman gives for these probabilities."""
        frequencies = {"D": 7, "A": 2, "B": 2, "C": 2, "\u03c9": 1}
        codebook = build_huffman_codebook(frequencies)
        lengths = sorted((len(word), symbol) for symbol, word in codebook.items())
        self.assertEqual([length for length, _symbol in lengths], [1, 3, 3, 3, 3])
        total = sum(frequencies.values())
        average = sum(len(codebook[s]) * c for s, c in frequencies.items()) / total
        self.assertAlmostEqual(average, 2.0, places=6)
        self.assertEqual(codebook["D"], "1")


class SheetDrawingTests(unittest.TestCase):
    """The drawing must read like the written column: symbols, brackets, dashed joins."""

    def setUp(self):
        self.root = build_huffman_tree(SHEET)
        self.markup = H.huffman_tree_html(self.root, SHEET, sum(SHEET.values()))

    def test_the_symbols_sit_in_one_column_most_probable_first(self):
        symbols = re.findall(r'<span class="sym">(.*?)</span>', self.markup)
        self.assertEqual(symbols, ["X1", "X3", "X5", "X2", "X4"])
        probabilities = re.findall(r'p = (\d\.\d{4})', self.markup)
        self.assertEqual(probabilities, ["0.3000", "0.2500", "0.2500", "0.1500", "0.0500"])

    def test_every_merged_total_is_written_at_its_junction(self):
        totals = re.findall(r'<span class="total"[^>]*>([\d.]+)</span>', self.markup)
        self.assertEqual(sorted(totals), ["0.2000", "0.4500", "0.5500", "1.0000"])

    def test_each_bracket_labels_its_upper_branch_zero_and_its_lower_one(self):
        self.assertEqual(len(re.findall(r'<span class="bits"[^>]*>0</span>', self.markup)),
                         len(_internal(self.root)))
        self.assertEqual(len(re.findall(r'<span class="bits"[^>]*>1</span>', self.markup)),
                         len(_internal(self.root)))

    def test_a_merged_total_feeds_a_later_merge_through_a_dashed_join(self):
        dashed = self.markup.count("wire v dashed")
        expected = sum(1 for node in _internal(self.root)
                       if not (node.zero.is_leaf and node.one.is_leaf))
        self.assertEqual(dashed, expected)
        self.assertEqual(expected, 2)  # 0.45 is built on 0.20, and the root on 0.45.

    def test_the_drawing_and_the_codebook_come_from_one_tree(self):
        self.assertEqual({symbol: word for symbol, word in self.root.leaves()},
                         build_huffman_codebook(SHEET))


if __name__ == "__main__":
    unittest.main()
