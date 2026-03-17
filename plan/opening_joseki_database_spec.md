# Opening + Joseki Database Spec

## Purpose

Build compact continuation databases by expanding plausible moves from a current frontier and pruning lines that do not deserve further study budget.

This document covers two related workflows:

- a full-board opening database,
- and a local-corner joseki database.

The goal is to describe the shared model and the important pruning choices at a high level.

---

## Core Idea

Both workflows treat database construction as repeated frontier expansion.

For each node on the current frontier:

1. realize the current study state,
2. run a KataHex raw-NN root probe,
3. admit a small candidate set,
4. evaluate the admitted continuations,
5. convert the checked results into comparable continuation weights,
6. multiply those weights into cumulative importance,
7. keep only the continuations that still deserve downstream budget,
8. continue one frontier layer deeper.

The important question is not “what is the single best move here?” It is “which continuations deserve to remain in a compact study database?”

---

## Why This Workflow Exists

A plain best-line search is too narrow for study purposes, while an unrestricted continuation tree grows too quickly to stay interpretable.

The workflow therefore uses:

- raw-NN policy to decide which moves are worth checking,
- child-position evaluation only as a local continuation score,
- cumulative importance to control future tree budget,
- and explicit pruning rules to keep the database focused.

The result is a study tree that stays broad near the root while cutting away continuations that are unimportant, redundant, or locally inert.

---

## Two Study Modes

The shared workflow supports two different node models.

### Openings

The opening database is a position-keyed DAG.

Each node corresponds to:

- one realized whole-board position,
- plus one retained parent and move for display and navigation.

The realized position is the expansion state and the evaluation/cache key.
Different move orders that reach the same position share one opening node, retaining the greatest incoming importance.

### Joseki

The joseki database is a position-keyed DAG that also tracks whether the previous ply was tenuki.

Each node corresponds to:

- one realized position inside a fixed family-specific balanced context,
- whether the previous ply was tenuki,
- plus one retained corner-local line for display and navigation.

The realized position and previous-tenuki state form the node identity.
Different lines that transpose to the same identity share one joseki node, retaining the greatest incoming importance.

---

## Shared Expansion Workflow

### 1) Realize the frontier

Each frontier node is converted into one concrete study position.
For openings, that is the whole-board position itself. For joseki, that is the realized corner line inside its fixed balance context.

### 2) Probe the position

Run a KataHex raw-NN root probe on the realized position.
Use it to rank candidate continuations by policy prior and to supply local child-position scores for the continuations that are later checked.

### 3) Admit a small candidate set

Only a small subset of continuations is allowed to consume child-evaluation budget.

The admission rule differs by study mode:

- openings use a small whole-board top-`k` policy, with a programmatically derived fair-opening root set and a small curated set of root-level importance exceptions where practical study coverage would otherwise be skewed,
- joseki uses local-corner continuations plus an optional tenuki continuation, with a curated family-specific root set and no retained second consecutive tenuki.

### 4) Evaluate admitted continuations

For each admitted continuation:

- realize the child position,
- evaluate it as needed,
- and interpret the result as a local continuation score for the player who just moved.
These scores are used locally for pruning and child comparison.

For opening website display, retained continuations may also be summarized into a propagated tree winrate by averaging
child winrates in proportion to retained policy mass. This is intended as a coherent study value over the retained
tree rather than a strict best-reply value.

### 5) Convert to continuation weights

Checked continuations are mapped onto a comparable scale at the current node.
The exact normalization differs between the two study modes, but in both cases the result is a continuation weight that feeds the cumulative importance rule.

### 6) Apply cumulative-importance pruning

Child importance is computed by multiplying:

- the parent node importance,
- the continuation weight,
- and a global per-ply decay.
Only continuations whose resulting child importance remains above the configured floor are kept for further expansion.

### 7) Expand by frontier layers

Expansion proceeds one layer at a time rather than taking one line to full depth before moving on.
This keeps partial outputs useful and naturally preserves more breadth near the top of the study tree.

---

## Pruning Philosophy

The most important design choice is not the exact evaluation metric.
It is how study budget is withheld.

The pruning philosophy is:

- do not spend child-evaluation budget on too many candidates,
- allow a small penalized tail beyond the main retained set where useful for study coverage, but do not let that tail define the local baseline for continuation quality,
- do not keep continuations whose cumulative importance has already collapsed,
- do not give tenuki the same downstream budget as sustained local joseki play,
- and do not spend separate budget on continuations that are provably dead or redundant.

Example: in the acute-corner case with red `b4`, blue `c2`, and `a1-a4,b1-b3` all empty, moves in that dead region should not consume separate candidate budget.

These decisions are intentional study-policy choices.
They are not claims that every omitted move is globally bad or that every retained move is uniquely correct.

---

## Output

Both workflows produce:

- a retained continuation tree,
- node-level importance values,
- checked-candidate metadata explaining which continuations were considered,
- and a frontier-layered database that remains usable even before expansion is complete.

The opening output is best thought of as a compact whole-board opening corpus.
The joseki output is best thought of as a compact local-corner line tree.

### Build, resume and inspect

Run the builders from the repository root. They checkpoint the tree after each completed layer. Defaults and raw network caches are separate by board size, and by corner family for Joseki.

| Study | Tree | Raw NN cache |
| --- | --- | --- |
| Openings | `artifacts/openings/openings-s{size}.json.gz` | `openings_raw_nn_cache_s{size}.json.gz` in the same directory |
| Joseki | `artifacts/joseki/joseki-{family}-s{size}.json.gz` | `joseki_raw_nn_cache_{family}_s{size}.json.gz` in the same directory |

The family in filenames is lowercase. Set `--out` to a file ending in `.json` for plain JSON. This changes only the tree path. A build replays the graph using its evaluation cache. Keep one builder per cache and use the same model, engine and settings for all entries. When changing those inputs, move the corresponding cache aside. A rounded website bundle cannot replace raw evaluations.

Use `from study import artifact_json, raw_nn` and `artifact_json.load(path)` to inspect either container. In an ordinary evaluation row, `r` is red winrate in millionths. When a policy is present, `m` lists move names in rank order separated by spaces. `p` contains the leading prior in millionths and then the decreases between consecutive priors. `raw_nn.cached_moves(row)` yields move and absolute integer prior pairs. `raw_nn.decode_payload(row)` returns probabilities. The opening study can retain a shorter policy prefix with the last cleaned rank in `c` when the remaining candidates cannot clear the importance cutoff. Pass keeps its policy rank and does not consume a board-move slot.

After a child evaluation the cache may hold only a winrate until the next frontier is known. A policy refill retains that winrate so a different batch cannot silently alter a score already used by the parent. Run `--prune-cache` against a saved study to keep the needed records and remove unused policies. With a custom tree path the tree header determines the corresponding cache. The unpruned checkpoint is copied to a sibling ending in `.backup-{timestamp}.json.gz` before replacement.

---

## Non-Goals

This workflow is not intended to:

- solve openings,
- prove exact equivalence classes in general,
- replace swap analysis with continuation-tree search,
- enumerate every plausible legal continuation,
- or treat raw-NN child evaluations as game-theoretic backed-up values.
