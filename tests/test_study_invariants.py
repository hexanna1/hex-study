import math
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joseki_database as joseki
import opening_database as openings
from study import artifact_json, hex_board, native_tools, pattern_scoring, search
from study.pattern_notation import LabeledPattern, canonicalize, normalized_orientations


class StudyInvariantTests(unittest.TestCase):
    def test_position_state_replays_swap_pass_and_cursor_before_merging_transpositions(self):
        state = hex_board.position_state
        self.assertEqual(state("5c1,b3:s,a1"), state("5c1,:pc2"))
        self.assertNotEqual(state("5c1,a1:p"), state("5c1,a1"))
        self.assertEqual(state("21c1,a1d2k11l11"), state("21c1,k11d2a1l11"))

    def test_native_triangle_reduction_depends_on_orientation_and_mover(self):
        rules = native_tools.move_rules(
            positions=["11c1,a3f6b3g6", "11c1,f6c1g6c2h6", "11c1,a3"], board_size=11,
        )
        moves = [["a2", "b2", "c2"], ["b1", "b2", "b3"], ["a2", "b2"]]
        reduced = [[rule.get(m, m) for m in row] for rule, row in zip(rules, moves)]
        self.assertEqual(reduced, [["c2"] * 3, ["b3"] * 3, ["a2", "b2"]])

    def test_pattern_and_reply_keep_their_keys_across_all_board_frames(self):
        stones = ((0, 0), (1, 0), (-1, 1), (0, 1), (0, 2))
        pattern = LabeledPattern(((0, 0), (0, 1), (1, -1)), ((1, 0), (2, 0)))
        frames = normalized_orientations(stones + ((2, -1),))
        for i, (points, shift) in zip(range(12), frames, strict=True):
            self.assertEqual(canonicalize(LabeledPattern(points[:3], points[3:5])), pattern)
            q, r = points[-1]
            meta = dict(orientation_transform_id=i, orientation_norm_shift=shift, board_offset=(10, 10), local_key_orbit=[])
            cell = hex_board.point_to_cell(q + 10, r + 10)
            self.assertEqual(pattern_scoring.candidate_key(cell, meta), "2,-1")

    def test_ablation_averages_equivalent_moves_in_logits_and_anchors_to_best_generic_move(self):
        def samples(values):
            moves = [("m1", "pass_proxy"), ("a1", "a"), ("a2", "a"), ("b1", "b")]
            return [
                dict(experiment="e", move=move, candidate_key_local=key, winrate=p, stone_fraction=None)
                for (move, key), p in zip(moves, values)
            ]

        rows, _ = pattern_scoring.apply_ablation_calibration(
            summary_rows_with=samples([0.5, 0.5, 0.9, 0.8]),
            summary_rows_without=samples([0.5, 0.5, 0.5, 0.8]),
            root_ablation_by_experiment={"e": dict(with_root_winrate=0.6, without_root_winrate=0.4)},
        )
        scores = {r["candidate_key_local"]: r["corrected_value"] for r in rows}
        # A's geometric mean odds are 3. B sets the generic odds at 4.
        self.assertAlmostEqual(scores["a"], math.log(3) + math.log(4))
        self.assertAlmostEqual(scores["b"], math.log(4))
        self.assertAlmostEqual(scores["pass_proxy"], 0)

    def test_pooling_precedes_normalization(self):
        # Normalizing separately would reverse the winning candidate.
        rows = [
            dict(experiment=experiment, move=key, candidate_key_local=key, corrected_value=value)
            for experiment, values in (("e1", (100, 20)), ("e2", (1, 50)))
            for key, value in zip(("a", "b"), values)
        ]
        pooled = pattern_scoring.pool_candidates(rows, total_representatives=2)
        self.assertEqual([r["candidate_key_local"] for r in pooled], ["a", "b"])
        self.assertAlmostEqual(pooled[1]["mean_stone_fraction"], 70 / 101)

    def _opening_nodes(self, starts, evaluate, public, private, width):
        engine = Mock()
        engine.evaluate.side_effect = lambda position_inputs, **kw: {
            p: evaluate(hex_board.serialized_moves(p)[1]) for p in position_inputs
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(openings, "_root_representatives", return_value=starts):
            out = Path(tmp) / "book.json.gz"
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            openings.build(search.Evaluator(db, engine, 9, width), out, public, private)
            return artifact_json.load(out)["n"]

    def test_public_cutoff_does_not_split_search_batches(self):
        evaluated = []

        def evaluate(moves):
            evaluated.append(moves)
            if len(moves) == 1:
                return dict(r=0.75 if moves == ["b8"] else 0.5, m=[["d5", 0.6], ["e5", 0.3], ["f5", 0.1]])
            return dict(r=0.25, m=[["f6", 1]])

        short = self._opening_nodes(["c3"], evaluate, 2, 4, 3)
        order = evaluated.copy()
        evaluated.clear()
        full = self._opening_nodes(["c3"], evaluate, 4, 4, 3)
        self.assertEqual(order, evaluated)
        self.assertEqual(len(short), 3)
        self.assertEqual(short[1]["t"], full[1]["t"])

    def test_opening_replay_can_publish_a_late_reply_first(self):
        def evaluate(moves):
            if len(moves) == 1:
                return dict(r=0.75 if moves == ["b8"] else 0.5, m=[["d5", 0.6], ["e5", 0.4]])
            return dict(r=0.9 if "d5" in moves else 0.1, m=[["f6", 1]])

        nodes = self._opening_nodes(["c3"], evaluate, 2, 3, 1)
        self.assertEqual([n["t"] for n in nodes[1:]], [700, 100])

    def test_opening_coverage_does_not_vote_in_parent_winrate(self):
        def evaluate(moves):
            if len(moves) == 1:
                return dict(r=0.75 if moves == ["b8"] else 0.5, m=[["d5", 0.99], ["e5", 0.01]])
            return dict(r=0.25 if "d5" in moves else 0.95, m=[["f6", 1]])

        nodes = self._opening_nodes(["c3"], evaluate, 3, 3, 1)
        self.assertEqual([n["t"] for n in nodes[1:]], [375, 250, 950])

    def test_opening_transposition_shares_values_but_credits_only_the_path_taken(self):
        def evaluate(moves):
            reply = {1: "d5", 2: "e3" if "c3" in moves else "c3", 3: "f6", 4: "g7"}[len(moves)]
            red = 0.75 if moves == ["b8"] or len(moves) == 4 else 0.5
            return dict(r=red, m=[[reply, 1]])

        nodes = self._opening_nodes(["c3", "e3"], evaluate, 5, 6, 2)
        self.assertEqual(len(nodes), 6)
        self.assertEqual([node["v"] for node in nodes], [6, 3, 3, 2, 2, 2])
        self.assertEqual([len(row["c"]) for row in nodes[3:]], [1, 1, 0])
        self.assertGreater(nodes[1]["t"], 500)
        self.assertEqual(nodes[1]["t"], nodes[2]["t"])

    def test_joseki_start_weights_are_relative_within_each_corner(self):
        for family, weights in joseki.JOSEKI_ALLOCATION_MULTIPLIERS.items():
            normalized = joseki._start_weights(family)
            self.assertAlmostEqual(math.fsum(normalized.values()), len(weights))
            for move, weight in weights.items():
                self.assertAlmostEqual(normalized[move], weight * len(weights) / math.fsum(weights.values()))
            for scale in (7, 1 / 3):
                scaled = {move: scale * weight for move, weight in weights.items()}
                with patch.dict(joseki.JOSEKI_ALLOCATION_MULTIPLIERS, {family: scaled}):
                    self.assertEqual(joseki._start_weights(family), normalized)

        def normalize(values):
            starts = {(i, i): w for i, w in enumerate(values, 1)}
            with patch.dict(joseki.JOSEKI_ALLOCATION_MULTIPLIERS, {"A": starts}):
                return joseki._start_weights("A")

        self.assertEqual(normalize([0.1, 1.8, 1, 1]), normalize([0.3, 5.4, 3, 3]))

    def test_joseki_pass_proxy_leaves_local_edge_replies_available(self):
        # At O[4,2] on 11x11, the middle of Blue's edge (a6) is a local reply.
        def evaluate(position):
            blue = hex_board.serialized_moves(position)[1][1::2]
            return dict(r=0.25 if "a6" in blue else 0.5, m=[["a6", 0.6], ["h2", 0.3], ["h3", 0.1]])

        engine = Mock()
        engine.evaluate.side_effect = lambda position_inputs, **kw: {p: evaluate(p) for p in position_inputs}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(joseki.JOSEKI_ALLOCATION_MULTIPLIERS, {"O": {(4, 2): 1}}):
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            out = Path(tmp) / "corner.json.gz"
            joseki.build(search.Evaluator(db, engine, 11, 4), "O", out, public=2)
            self.assertEqual([n["l"] for n in artifact_json.load(out)["n"]], ["", "O[4,2]", "O[4,2:6,1]"])

    def test_joseki_shares_comparisons_but_never_links_two_tenukis(self):
        def evaluate(position):
            moves = hex_board.serialized_moves(position)[1]
            # The first two outside moves can land on different plies.
            policy = [m for m in ("n14", "p13", "l15", "q14", "h7", "i8", "h9") if m not in moves]
            policy.append(next("f" + str(i) for i in range(1, 20) if "f" + str(i) not in moves))
            red = 0.48 if "q14" in moves[::2] else 0.5
            if "j1" in moves or "a10" in moves:
                red = 0.25 if "j1" in moves else 0.75
            return dict(r=red, m=[[move, 0.1] for move in policy])

        engine = Mock()
        engine.evaluate.side_effect = lambda position_inputs, **kw: {p: evaluate(p) for p in position_inputs}
        with tempfile.TemporaryDirectory() as tmp:
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            out = Path(tmp) / "corner.json.gz"
            evaluator = search.Evaluator(db, engine, 19, 16)
            joseki.build(evaluator, "A", out, public=160)
            nodes = artifact_json.load(out)["n"]
            self.assertEqual(len(nodes) - 1, 160)
            engine.evaluate.reset_mock()
            replay = search.Evaluator(db, engine, 19, 16)
            joseki.build(replay, "A", out, public=32)
            engine.evaluate.assert_not_called()
            smaller = artifact_json.load(out)["n"]
            self.assertEqual(len(smaller) - 1, 32)
            self.assertEqual(len(smaller[0]["c"]), 4)
            self.assertLess(len(replay.used), len(evaluator.used))

        def follow(*line):
            node = nodes[0]
            for point in line:
                edge = next(c for c in node["c"] if c.get("l") == point)
                node = nodes[edge["c"]]
            return node

        after_local = follow([7, 6], None, [7, 4], [6, 6])
        after_tenuki = follow([7, 6], [6, 6], [7, 4], None)
        self.assertEqual(after_local["p"], after_tenuki["p"])
        self.assertEqual(after_local["v"], after_tenuki["v"])
        self.assertEqual([c["s"] for c in after_local["c"]], [c["s"] for c in after_tenuki["c"]])
        tenuki = next(c for c in after_tenuki["c"] if c["k"] == "tenuki")
        local = next(c for c in after_tenuki["c"] if c.get("l") == [6, 3])
        self.assertLess(local["s"], 1000)
        self.assertEqual(tenuki["s"], 1000)
        self.assertNotIn("c", tenuki)
