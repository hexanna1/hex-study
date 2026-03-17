"""Exercise the Python and native writers against the site's actual decoders."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import joseki_website_data
import opening_website_data
import pattern_website_data
from study import artifact_json
from study.pattern_notation import parse_pattern


def decode(name, bundle, inspect):
    script = """
        global.window = global
        require('./docs/position.js')
        require('./docs/ui/study.js')
        const name = process.argv[1]
        require('./docs/' + name + '_codec.js')
        const api = name === 'joseki' ? createJosekiCodec(['A', 'O'])
            : name === 'patterns' ? HexPatternCodec : HexOpeningCodec
        const data = api.normalizeLoadedData(Uint8Array.from(require('fs').readFileSync(0)).buffer)
    """ + inspect
    return json.loads(subprocess.check_output(
        ["node", "-e", script, name], input=bundle, cwd=Path(__file__).resolve().parents[1],
    ))


@unittest.skipUnless(shutil.which("node"), "Node is required for the website decoders")
class WebsiteCodecTests(unittest.TestCase):
    def test_pattern_coordinates_and_proof_markers(self):
        # The first row includes every adjacent point in the bundle. The second needs a mask.
        patterns = {
            "+[0,0]-[0,1]": {"p": "red", "c": [[-1, 0, 1001], [-1, 1, 0], [-1, 2, 1000]], "t": 401},
            "+[]-[0,0]": {"p": "blue", "c": [[-3, 1, 999], [-2, 1, 1002]]},
        }
        rows = [
            pattern_website_data._pack_row(parse_pattern(key), row["c"], row.get("t"))
            for key, row in patterns.items()
        ]
        bundle = pattern_website_data._build_pattern_bundle(rows, len(rows))
        self.assertEqual(decode("patterns", bundle, """
            const entries = {}
            for (let i = 0; i < data.pattern_count; i++) {
                const key = api.patternForIndex(data, i)
                entries[key] = api.patternEntryForLookupInData(data, api.parsePattern(key))
            }
            console.log(JSON.stringify(entries))
        """), patterns)

    def test_opening_shared_child_and_inherited_metric(self):
        def edge(move, prior, child, winrate):
            return dict(move=move, prior=prior, child=child, tree_mover_winrate=winrate)

        nodes = [
            dict(ply=0, importance=1, candidates=[edge("a1", 0.6, 1, 0.65), edge("b1", 0.4, 2, 0.65)]),
            dict(ply=1, importance=0.2, tree_red_winrate=0.65, candidates=[edge("c1", 1, 3, 0.35)]),
            dict(ply=1, importance=0.2, tree_red_winrate=0.65, candidates=[edge("c2", 1, 3, 0.35)]),
            dict(ply=2, importance=0.2, tree_red_winrate=0.65, candidates=[]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            artifact_json.dump_tree(Path(tmp) / "openings-s3.json.gz", dict(board_size=3, root=0, nodes=nodes))
            bundle = opening_website_data.build_opening_bundle(artifacts_root=Path(tmp), board_size=3)
        self.assertEqual(decode("openings", bundle, """
            const root = api.decodeOpeningNode(data, 0, '', null, 0).candidates
            const rows = root.map(c => {
                const node = api.decodeOpeningNode(data, c.childIndex, c.move, c.redMetric, 1)
                const reply = node.candidates[0]
                return [c.move, c.prior, c.redMetric, reply.move, reply.childIndex, reply.tree_mover_winrate]
            })
            console.log(JSON.stringify(rows))
        """), [["a1", 0.6, 650, "c1", 3, 0.35], ["b1", 0.4, 650, "c2", 3, 0.35]])

    def test_joseki_interning_counts_paths_not_unique_leaves(self):
        def node(line, *moves):
            return dict(line=line, importance=1, candidates=list(moves))

        def local(col, child):
            return dict(kind="local", local=[col, 1], stone_fraction=0.9, child=child)

        def tenuki(child):
            return dict(kind="tenuki", stone_fraction=0.6, child=child)

        nodes = [
            node("", local(1, 1), local(2, 2)),
            node("A[1,1]", local(3, 3), tenuki(5)),
            node("A[2,1]", local(3, 4), tenuki(6)),
            *(node(f"A[{line}]", tenuki(None)) for line in ("1,1:3,1", "2,1:3,1", "1,1:", "2,1:")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            artifact = dict(family="A", board_size=19, nodes=nodes)
            artifact_json.dump_tree(Path(tmp) / "joseki-a-s19.json.gz", artifact)
            bundle = joseki_website_data.build_family_bundle(artifacts_root=Path(tmp), family="A", board_size=19)
        self.assertEqual(decode("joseki", bundle, """
            const paths = (local, counts) => Array.from({length: counts[data.rootIndex]},
                (_, rank) => api.josekiLineForRandomRank(data, 'leaf', local, rank))
            console.log(JSON.stringify([data.nodeCount, paths(false, data.leafCounts),
                paths(true, data.localLeafDescendants)]))
        """), [3, ["A[1,1:3,1]", "A[1,1:]", "A[2,1:3,1]", "A[2,1:]"], ["A[1,1:3,1]", "A[2,1:3,1]"]])
