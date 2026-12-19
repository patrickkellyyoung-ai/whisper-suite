"""APEX2-012 acceptance: persona relationship & consensus tracker."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.consensus_tracker import (
    ConsensusError, ConsensusResult, ConsensusTracker, TOKEN,
)


class ConsensusTrackerTests(unittest.TestCase):
    def make_tracker(self):
        t = ConsensusTracker(consensus_threshold=0.75, quorum_fraction=0.5, min_quorum=2)
        for p in ("ada", "rex", "tess", "mira"):
            t.register_persona(p)
        return t

    def test_unanimous_agreement_is_consensus(self):
        t = self.make_tracker()
        t.record_vote("api-v2", "ada", "agree", 0.9, "clean interface")
        t.record_vote("api-v2", "rex", "agree", 0.8)
        r = t.record_vote("api-v2", "tess", "agree", 0.7)
        self.assertIsInstance(r, ConsensusResult)
        self.assertEqual(r.status, "consensus")
        self.assertEqual(r.consensus_score, 1.0)
        self.assertEqual(r.voters, 3)
        self.assertEqual(r.agree, ["ada", "rex", "tess"])
        self.assertEqual(r.dissenters, [])
        self.assertTrue(r.quorum_met)
        self.assertTrue(t.has_consensus("api-v2"))

    def test_unanimous_disagreement_is_consensus_against(self):
        t = self.make_tracker()
        t.record_vote("risky", "ada", "disagree", 0.9)
        t.record_vote("risky", "rex", "disagree", 0.8)
        r = t.record_vote("risky", "tess", "disagree", 0.7)
        self.assertEqual(r.status, "consensus")
        self.assertEqual(r.consensus_score, -1.0)
        self.assertEqual(r.dissenters, [])

    def test_split_vote_is_contested_or_deadlock(self):
        t = self.make_tracker()
        t.record_vote("db-choice", "ada", "agree", 0.9)
        t.record_vote("db-choice", "rex", "disagree", 0.9)
        r = t.issue_summary("db-choice")
        self.assertIn(r.status, ("deadlock", "contested"))
        self.assertEqual(r.consensus_score, 0.0)
        self.assertEqual(r.weighted_support, 0.9)
        self.assertEqual(r.weighted_oppose, 0.9)

    def test_confidence_weighting_decides_leaning(self):
        t = self.make_tracker()
        t.record_vote("cache", "ada", "agree", 1.0)
        t.record_vote("cache", "rex", "agree", 0.8)
        t.record_vote("cache", "tess", "disagree", 0.2)
        r = t.issue_summary("cache")
        # weighted support 1.8 vs oppose 0.2 => score 0.8 >= 0.75 threshold, quorum 3>=2
        self.assertEqual(r.status, "consensus")
        self.assertAlmostEqual(r.consensus_score, 0.8, places=4)
        self.assertEqual(r.dissenters, ["tess"])
        self.assertEqual(r.neutral, [])

    def test_quorum_gating_with_expected_voters(self):
        t = self.make_tracker()
        t.set_expected_voters("launch", ["ada", "rex", "tess", "mira"])
        t.record_vote("launch", "ada", "agree", 1.0)
        r = t.issue_summary("launch")
        self.assertFalse(r.quorum_met)
        self.assertEqual(r.status, "leaning")
        t.record_vote("launch", "rex", "agree", 1.0)
        r = t.issue_summary("launch")
        self.assertTrue(r.quorum_met)  # 2 of 4 expected meets quorum 2
        self.assertEqual(r.status, "consensus")

    def test_neutral_and_alias_stances(self):
        t = self.make_tracker()
        t.record_vote("docs", "ada", "approve", 1.0)
        t.record_vote("docs", "rex", "abstain", 1.0)
        r = t.record_vote("docs", "tess", "support", 0.5)
        self.assertEqual(r.agree, ["ada", "tess"])
        self.assertEqual(r.neutral, ["rex"])
        self.assertEqual(r.status, "consensus")
        # confidence = decisive weight (agree+disagree) / total weight including neutral
        self.assertEqual(r.confidence, round((1.0 + 0.5) / 2.5, 4))
        self.assertEqual(r.confidence, 0.6)

    def test_no_votes_summary_and_unknown_issue(self):
        t = self.make_tracker()
        r = t.issue_summary("never-reviewed")
        self.assertEqual(r.status, "no_votes")
        self.assertEqual(r.voters, 0)
        self.assertFalse(r.quorum_met)
        self.assertEqual(r.consensus_score, 0.0)
        self.assertFalse(t.has_consensus("never-reviewed"))

    def test_revoting_replaces_stance_without_double_counting_affinity(self):
        t = self.make_tracker()
        t.record_vote("issue", "ada", "agree", 0.8)
        t.record_vote("issue", "rex", "agree", 0.8)
        before = t.relationship("ada", "rex")
        self.assertEqual(before["interactions"], 1)
        # re-vote same stance: no new relationship increment
        t.record_vote("issue", "ada", "agree", 0.9)
        after = t.relationship("ada", "rex")
        self.assertEqual(after["interactions"], 1)
        # flip stance: relationship changes direction and still counts once
        t.record_vote("issue", "ada", "disagree", 0.9)
        flipped = t.relationship("ada", "rex")
        self.assertEqual(flipped["interactions"], 2)
        self.assertEqual(flipped["affinity"], 0.0)
        self.assertEqual(t.issue_summary("issue").voters, 2)

    def test_relationships_allies_and_opponents(self):
        t = self.make_tracker()
        # ada and tess vote together twice; rex opposes them twice
        for issue in ("i1", "i2"):
            t.record_vote(issue, "ada", "agree", 1.0)
            t.record_vote(issue, "tess", "agree", 1.0)
            t.record_vote(issue, "rex", "disagree", 1.0)
        ally = t.relationship("ada", "tess")
        self.assertEqual(ally["label"], "ally")
        self.assertEqual(ally["affinity"], 2.0)
        self.assertEqual(ally["alignment_rate"], 1.0)
        opp = t.relationship("ada", "rex")
        self.assertEqual(opp["label"], "opponent")
        self.assertEqual(opp["affinity"], -2.0)
        self.assertIn("tess", t.allies("ada"))
        self.assertIn("rex", t.opponents("ada"))
        self.assertEqual(t.relationship("ada", "ada")["label"], "self")
        neutral = t.relationship("ada", "mira")
        self.assertEqual(neutral["label"], "neutral")
        self.assertEqual(neutral["interactions"], 0)

    def test_relationship_matrix_shape(self):
        t = self.make_tracker()
        t.record_vote("i1", "ada", "agree", 1.0)
        t.record_vote("i1", "rex", "agree", 1.0)
        matrix = t.relationship_matrix()
        self.assertEqual(set(matrix.keys()), {"ada", "rex", "tess", "mira"})
        self.assertNotIn("ada", matrix["ada"])
        self.assertEqual(matrix["ada"]["rex"]["label"], "ally")
        self.assertEqual(matrix["rex"]["ada"]["label"], "ally")

    def test_neutral_votes_do_not_move_relationships(self):
        t = self.make_tracker()
        t.record_vote("n1", "ada", "neutral", 0.5)
        t.record_vote("n1", "rex", "agree", 0.9)
        rel = t.relationship("ada", "rex")
        self.assertEqual(rel["interactions"], 0)
        self.assertEqual(rel["affinity"], 0.0)

    def test_leaderboard_activity(self):
        t = self.make_tracker()
        for p in ("ada", "rex", "tess"):
            t.record_vote("good", p, "agree", 1.0)
        t.record_vote("good", "mira", "disagree", 1.0)
        board = t.leaderboard()
        self.assertEqual(len(board), 4)
        by_id = {row["persona_id"]: row for row in board}
        self.assertEqual(by_id["ada"]["votes"], 1)
        self.assertEqual(by_id["ada"]["with_majority"], 1)
        self.assertEqual(by_id["mira"]["dissent"], 1)
        self.assertEqual(by_id["ada"]["agreement_rate"], 1.0)

    def test_snapshot_round_trip(self):
        t = self.make_tracker()
        t.set_expected_voters("e1", ["ada", "rex"])
        t.record_vote("e1", "ada", "agree", 0.9, "ok")
        t.record_vote("e1", "rex", "disagree", 0.4, "no")
        t.record_vote("e2", "ada", "agree", 1.0)
        t.record_vote("e2", "tess", "agree", 1.0)
        snap = t.to_dict()
        clone = ConsensusTracker.from_dict(snap)
        self.assertEqual(clone.all_issues(), ["e1", "e2"])
        self.assertEqual(clone.issue_summary("e1").to_dict(), t.issue_summary("e1").to_dict())
        self.assertEqual(clone.relationship("ada", "tess")["affinity"],
                         t.relationship("ada", "tess")["affinity"])
        self.assertEqual(clone.cast(), t.cast())

    def test_validation_errors(self):
        t = self.make_tracker()
        for bad in (
            lambda: t.record_vote("", "ada", "agree"),
            lambda: t.record_vote("x", "", "agree"),
            lambda: t.record_vote("x", "ada", "maybe"),
            lambda: t.record_vote("x", "ada", "agree", 1.5),
            lambda: t.record_vote("x", "ada", "agree", -0.1),
            lambda: t.issue_summary(""),
            lambda: t.relationship("", "ada"),
            lambda: t.allies(""),
            lambda: t.set_expected_voters("", ["ada"]),
            lambda: t.register_persona("   "),
            lambda: ConsensusTracker(consensus_threshold=0),
            lambda: ConsensusTracker(consensus_threshold=1.5),
            lambda: ConsensusTracker(quorum_fraction=0),
            lambda: ConsensusTracker(min_quorum=0),
            lambda: ConsensusTracker(relationship_decay=0),
            lambda: ConsensusTracker.from_dict([]),
        ):
            with self.assertRaises(ConsensusError):
                bad()


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConsensusTrackerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
