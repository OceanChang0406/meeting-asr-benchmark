"""Synthetic normalized transcripts only."""

import unittest

from src.eval.fusion import fuse_transcripts


class FusionTests(unittest.TestCase):
    def test_local_consensus_and_original_offsets(self):
        main = ["甲乙丙", "丁戊己"]
        peer = ["甲庚丙", "丁辛己"]
        self.assertEqual(fuse_transcripts(main, peer, peer), ("甲庚丙丁辛己", [(1, 2, "庚"), (4, 5, "辛")]))
        self.assertEqual(fuse_transcripts(main, peer, peer, policy="A"), ("甲乙丙丁戊己", []))

    def test_single_edits_take_priority_over_overlapping_phrase(self):
        main = ["甲乙春夏秋丙丁"]
        peer = ["甲乙雨夏風丙丁"]
        # A single phrase edit would produce the same text but different offsets.
        for policy in ("F", "G"):
            with self.subTest(policy=policy):
                text, edits = fuse_transcripts(main, peer, peer, policy=policy)
                self.assertEqual(text, peer[0])
                self.assertEqual(edits, [(2, 3, "雨"), (4, 5, "風")])

    def test_no_consensus(self):
        for other in ([], [""], ["甲辛丙"], ["甲乙丙"]):
            self.assertEqual(fuse_transcripts(["甲乙丙"], ["甲庚丙"], other), ("甲乙丙", []))

    def test_two_char_anchors_and_insertions(self):
        for before, after in [("", "雨"), ("春夏", "秋冬"), ("春夏", "雨"), ("雨", "春夏秋冬")]:
            peer = ["甲乙" + after + "丙丁"]
            self.assertEqual(fuse_transcripts(["甲乙" + before + "丙丁"], peer, peer),
                             (peer[0], [(2, 2 + len(before), after)]))

    def test_pure_deletion_is_f_only(self):
        main, peer = ["甲乙春丙丁"], ["甲乙丙丁"]
        self.assertEqual(fuse_transcripts(main, peer, peer), (main[0], []))
        self.assertEqual(fuse_transcripts(main, peer, peer, policy="F"), (peer[0], [(2, 3, "")]))

    def test_segment_edges(self):
        for main, peer in [(["甲", "乙丙"], ["甲辛丙"]), (["甲乙丙"], ["甲辛", "丙"]),
                           (["甲乙", "丙丁"], ["甲乙雨丙丁"]), (["甲乙丙丁"], ["甲乙雨丙", "丁"])]:
            self.assertEqual(fuse_transcripts(main, peer, peer), ("".join(main), []))

    def test_limits_and_protected_characters(self):
        for before, after in [("不", "雨"), ("春", "無"), ("六", "八"), ("夏", "2"), ("春", "X"),
                              ("春夏秋冬雨", "風")]:
            main, peer = ["甲乙" + before + "丙丁"], ["甲乙" + after + "丙丁"]
            self.assertEqual(fuse_transcripts(main, peer, peer), (main[0], []))

    def test_ambiguous_repeat(self):
        repeated = ["戊戊戊戊己丁丁丁丁丁丁乙"]
        self.assertEqual(fuse_transcripts(["戊戊戊戊己丁丁戊丁丁乙"], repeated, repeated)[1], [(7, 8, "丁")])
        short = ["甲春春丙"]
        self.assertEqual(fuse_transcripts(["甲春丙"], short, short), ("甲春丙", []))
        # Stable outer anchors can resolve the entire span without locating a single insertion.
        peer = ["甲乙春春丙丁"]
        self.assertEqual(fuse_transcripts(["甲乙春丙丁"], peer, peer), ("甲乙春春丙丁", [(2, 3, "春春")]))

    def test_invalid_inputs(self):
        for invalid in ("abc", [None], None):
            with self.assertRaises(ValueError):
                fuse_transcripts([], invalid, [])
        with self.assertRaises(ValueError):
            fuse_transcripts([], [], [], policy="unknown")
