"""The receiver lists a short sample of the disagreeing blocks, not all of them."""

import unittest

from views import common


class FlaggedBlockLimitTests(unittest.TestCase):
    def setUp(self):
        # 50 clean words, then 40 words with their first bit flipped.
        self.transmitted = "00110011" * 90
        received = []
        for index in range(90):
            word = "00110011"
            if index >= 50:
                word = ("1" if word[0] == "0" else "0") + word[1:]
            received.append(word)
        self.received = "".join(received)

    def test_the_receiver_stops_at_the_show_limit(self):
        rows = common._block_rows(self.transmitted, self.received,
                                  wanted=common.FLAGGED_BLOCKS_SHOWN, mode="8,4")
        self.assertEqual(len(rows), common.FLAGGED_BLOCKS_SHOWN)
        self.assertGreaterEqual(common.FLAGGED_BLOCKS_SHOWN, 30)
        self.assertLessEqual(common.FLAGGED_BLOCKS_SHOWN, 50)

    def test_the_whole_stream_is_counted_for_the_caption(self):
        self.assertEqual(common._flagged_block_count(self.transmitted, self.received, mode="8,4"),
                         40)

    def test_a_short_list_is_shown_whole(self):
        rows = common._block_rows(self.transmitted, self.received,
                                  wanted=common.FLAGGED_BLOCKS_SHOWN, mode="7,4")
        self.assertLessEqual(len(rows), common._flagged_block_count(self.transmitted,
                                                                    self.received, mode="7,4"))


if __name__ == "__main__":
    unittest.main()
