# Opening and joseki studies

The **Opening Explorer** estimates the chance of winning the game after each move. The **Joseki Explorer** estimates how much a move in the corner is worth compared with playing elsewhere.

Both studies aim to cover alternatives a human player might consider. They use KataHex to choose and evaluate moves, without using human game records. When two move orders reach the same position with the same player to move, they share the evaluation. You can still follow either sequence in the explorer.

Both studies skip some known dead cells and group certain equivalent moves. For example, if Red has `b4`, Blue has `c2` and the cells `a1–a4` and `b1–b3` are empty, the study skips those seven dead cells in the acute corner.

## Opening Explorer

### Which first moves are fair?

The study tests one representative of each pair of openings related by a 180° rotation. It also groups the strategically similar openings `a2`, `b2` and `c2` under `c2`.

To measure how close an opening is to even, the study converts Red’s estimated winrate to Elo and then to a fraction of a stone. An even position sets the 0.50 mark and the 2-2 obtuse corner (`b10` on 11×11) sets the 0.75 mark. The study keeps openings from 0.36 to 0.64 stones inclusive.

Openings closer to even generally get more search. An opening worth about 0.465 or 0.535 stones gets half the starting weight of an even opening. A few have individual multipliers to adjust coverage. A multiplier of 1.5 gives an opening 50% more weight than it would otherwise receive. The multiplier affects how often the study returns to that opening. It leaves the fairness test and the winrate calculation unchanged.

### How does the study choose what to explore?

Each search starts at a fair opening and follows a sequence of replies until it adds one new node. When a move leads to a position already studied in another line, the search can continue from there. Only the moves it actually follows gain a visit.

At each position the study chooses a reply for one of two reasons. Most of the time it searches for the strongest move. Some of the time it explores an alternative to broaden coverage. The decision is local. After choosing a move for coverage, the study can immediately start looking for the strongest answer.

**Prior** shows how likely KataHex’s neural network considered a move before search. For coverage, the study gives equal priority to the top four replies after the opening, the top three after the second move and the top two thereafter. Any other reply with at least 15% prior joins this group. Lower-ranked replies get progressively less attention. Within the leading group, the study favors whichever move has received the least search so far.

Coverage takes a larger share early in the game. For example, out of 1,000 searches below a position, about 420 choose a reply for coverage after the opening move, 177 after two moves and 74 after four moves.

### What does a winrate mean?

The winrate shown on a move estimates the chance that the player making it will win if both sides play strongly from there.

Suppose KataHex gives a reply a 40% prior, but deeper search finds that it loses. The study may still explore that reply extensively because a human player might want to understand it. As the evidence grows, the reply should have less and less influence on the winrate of the position **before** it was played.

The study averages the replies’ current winrates, giving each reply one vote each time the search for strong play chose it. The neural network’s initial estimate also gets one vote. For example, if the search chose a reply once for strong play and returned to it 40 times for coverage, that reply still gets one vote. The extra searches can improve the reply’s estimate and change which moves the search favors next.

The result is exact for completed games and for positions where the search finds a winning connection in one move. Otherwise, a position with no replies chosen for strong play keeps its initial estimate. All lines reaching the same position use its latest estimate.

These estimates are only as good as the replies found so far. A strong move can still be missing, and a promising line can look much worse after further search.

### How much of the search is visible?

Each **node** represents a distinct board position. The **public budget** counts the nodes shown in the explorer. The **private budget** counts all studied nodes, including the public ones. Both include the fair first moves and exclude the empty board and any extra first moves evaluated only for calibration.

With equal budgets, every studied node appears in the explorer. With a smaller public budget, the study chooses what to show after the full search finishes. It starts again from the fair openings with fresh counts, using the same opening weights and rules for strong play and coverage. This time it knows the final winrates of all studied replies from the start. A move found to be strong late in the search can therefore receive substantial follow-up in the explorer.

Each descent adds one new public position. Once a line has no more studied positions to show, the study spends the remaining budget elsewhere. Every studied move between public positions appears, even when another move order first reached the position. The selection process leaves the full search's winrates and visit counts unchanged.

**Nodes** shows how many distinct public nodes you can reach after the move, including the resulting position. If two replies later reach the same node, each reply’s count includes it. The total for the current node counts it only once and excludes the current node itself.

**Visits** shows how often the search reached the resulting position, including the first evaluation, private visits and visits for coverage. All move orders share the same count and winrate. A position can have many visits even when no replies are published.

**Core** selects nodes with substantial follow-up. A node qualifies if it has at least one published reply and its subtree contains at least the square root of the public node count. For example, in a book of 10,000 nodes, the threshold is 100 distinct nodes, including the selected node itself. The empty board is excluded.

**Leaf** selects lines with no further published reply. Both random modes sample move sequences, so you can reach the same position in different orders.

### How are the opening scores calculated?

Each search starts at the fair opening with the largest weight divided by one plus its visits. At a position after `d` moves, let `N` count all visits so far, including the initial evaluation. The next descent brings the number of searches below this position to `N`.

**Coverage.** If fewer than `floor(N × share)` searches here have chosen a reply for coverage, choose the reply maximizing `weight / (1 + total visits through that reply)`.

```text
share = 0.42 × (max(N, 100) / 1000)^(-0.08) / d^1.25
```

The leading group has weight 1 per reply. For the remaining replies in decreasing prior order, starting at `j = 0`, the weight is `prior^(1/3) × 2^(-j/4)`.

**Strong play.** Otherwise choose the reply with the highest PUCT score. Let `n` be one plus the number of strong-play choices at this position and `v` the number of those choices that selected this reply.

```text
score = q + c(n) × prior × sqrt(n) / (1 + v)
c(n) = (0.9 + 0.6 × ln(1 + n/500)) / 2
```

Here `q` is the reply’s estimated winrate for the player making the move. For an untried reply, use the player’s current winrate minus 0.1 times the square root of the sum of the priors of all replies already tried.

## Joseki Explorer

### What is a corner move worth?

On 19×19, the study compares four openings in the acute corner and four in the obtuse corner. Two stones elsewhere balance the board.

At each turn the player can answer locally or play elsewhere (**tenuki**). For tenuki, KataHex plays the highest-prior eligible move outside the corner. That stone stays on the board. To approximate **passing**, the neural network evaluates a separate move near the middle of the player’s own edge, without further search.

Each move’s score measures how much it improves the player’s log odds of winning over passing. The largest positive gain among all moves considered sets the value of **one stone** (100). If tenuki scores 100 and a local reply scores 80, answering locally gains four fifths as much as playing elsewhere. Moves no better than passing score zero.

After tenuki, the study scores a second tenuki to measure the urgency of answering locally. The explorer never follows two in a row, so if the second tenuki is best, every visible reply can score below 100.

When two move orders reach the same board, the replies have identical scores. The moves leading there can score differently because each had its own alternatives.

### Which lines appear in the explorer?

Local replies must be near a stone already in the corner. The study considers the local move with the highest prior, all other local moves with at least 0.02% prior and a few hand-picked early replies.

Local replies normally need a score of at least 85 to continue, and tenuki needs 92.5. Any number of replies can qualify. Lines run up to 17 moves.

The **public target** is 25,000 positions per corner. The study stops once it has compared replies at that many qualifying positions or runs out of lines to extend. It keeps all four first moves, fills the remaining places in order of decreasing weight and shows every qualifying move between the selected positions.

The count below a score includes the resulting position and all distinct positions reachable from it. A tenuki score without a count means there’s no published continuation. Board links omit the balancing stones and show tenuki as a pass.

**Core** and **Leaf** work as in the Opening Explorer. Both sample only lines ending in a local move whenever possible.

### How does the study divide its search?

The study can compare replies at a new position or search deeper after a particular reply. Deeper search follows the Opening Explorer’s strong-play rule anywhere on the board. Comparing a reply alone gives it no vote in the preceding position’s winrate.

For a line of weight `w`, a new comparison has priority `w` and deeper search has priority `w / (1 + visits to the resulting position)`. The study revises the weights as scores change.

Each move carries forward 85% of the line’s weight before adjustments.

* **Score.** Multiply by `f^(20d/(d+1))`, where `f` is the score divided by 100 and `d` counts moves from the first corner stone. This gives early moves more leeway.
* **Rank.** The leading group includes five local replies after the first move, four after the second, three after the third and two thereafter. Each rank below that group halves the weight again. Tenuki gets one eighth of its weight regardless of rank.
* **Selected moves.** The four first moves and a few hand-picked replies use fixed multipliers in place of the score and rank adjustments. The first-move multipliers average one within each corner.

When lines meet, the study uses the largest weight reaching that board. It counts arrivals after tenuki separately because only a line ending in a local move can continue with tenuki.
