import math
import unittest
from unittest.mock import patch

import joseki_database as joseki
import opening_database as openings
from study import hex_board, native_tools, pattern_scoring
from study.pattern_notation import LabeledPattern, canonicalize, normalized_orientations


class StudyInvariantTests(unittest.TestCase):
    def test_cache_identity_replays_swap_pass_and_cursor_before_merging_transpositions(self):
        key = hex_board.position_cache_key
        self.assertEqual(key("5c1,b3:s,a1"), key("5c1,:pc2"))
        self.assertNotEqual(key("5c1,a1:p"), key("5c1,a1"))
        self.assertEqual(key("21c1,a1d2k11l11"), key("21c1,k11d2a1l11"))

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
            meta = dict(orientation_transform_id=i, orientation_norm_shift=shift, board_offset=(10, 10))
            cell = hex_board.point_to_cell(q + 10, r + 10)
            self.assertEqual(pattern_scoring.candidate_key(cell, meta), "2,-1")

    def test_ablation_averages_equivalent_moves_in_logits_and_anchors_to_best_generic_move(self):
        def samples(values):
            moves = [("m1", "pass_proxy"), ("a1", "a"), ("a2", "a"), ("b1", "b")]
            return [
                dict(experiment="e", move=move, candidate_key_local=key, mean_winrate=p, n=1)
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
            dict(experiment=experiment, candidate_key_local=key, corrected_value=value)
            for experiment, values in (("e1", (100, 20)), ("e2", (1, 50)))
            for key, value in zip(("a", "b"), values)
        ]
        pooled = pattern_scoring.pool_candidates(rows, total_representatives=2)
        self.assertEqual([r["candidate_key_local"] for r in pooled], ["a", "b"])
        self.assertAlmostEqual(pooled[1]["mean_stone_fraction"], 70 / 101)

    def test_opening_value_renormalizes_retained_priors_and_flips_mover(self):
        def edge(prior, raw, *, child=None, retained=True):
            return dict(prior=prior, raw_mover_winrate=raw, child=child, retained=retained)

        first = edge(None, 0.74, child=1)
        replies = [edge(0.3, 0.2), edge(0.1, 0.6), edge(0.6, 0.9, retained=False)]
        openings._apply_prior_weighted_graph_values(nodes=[
            dict(ply=0, candidates=[first]), dict(ply=1, candidates=replies),
        ])
        self.assertAlmostEqual(first["tree_mover_winrate"], 0.7)

    def test_only_a_suppressed_second_tenuki_can_set_the_baseline_outside_the_head(self):
        local = {
            "s19": dict(local=(1, 1), cleaned_rank=1, prior=0.2),
            "s18": dict(local=(2, 1), cleaned_rank=2, prior=0.1),
        }
        rates = {"j1": 500000, "s19": 790000, "s18": 780000, "d12": 800000}
        payloads = {m: {"r": r} for m, r in rates.items()}
        # Keep s19 as the sole head move. After a local play it sets the scale.
        # After tenuki the unavailable second tenuki still sets the scale.
        for previous, baseline in (((1, 2), 79), (None, 80)):
            node = joseki.JosekiNode("A", ((5, 4), previous), "19c1,p15a10")
            expansion = joseki.NodeExpansion(node.position, "d12", local, {m: m for m in rates})
            with (
                patch.object(joseki, "_top_k_for_ply", return_value=1),
                patch.multiple(joseki, STONE_FRACTION_MIN=0, TENUKI_IMPORTANCE_MULT=0.5),
            ):
                record, _ = joseki._finalize_node_expansion(node, expansion, raw_nn_payloads=payloads)
            tenuki, _, tail = record["candidates"]
            self.assertNotIn("child", tenuki)
            expected = math.log(78 / 22) / math.log(baseline / (100 - baseline))
            self.assertAlmostEqual(tail["stone_fraction"], expected, places=3)
