"""The Huffman merge diagram must never draw two junctions on one spot."""

import unittest

from infotheory.prefix import build_huffman_codebook, build_huffman_tree
from views.html import _internal, _place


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
        self.assertEqual(codebook["D"], "0")


if __name__ == "__main__":
    unittest.main()
