#pragma once

#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using Point = std::pair<int, int>;

struct Position {
  int size;
  bool red_to_play;
  std::vector<Point> red;
  std::vector<Point> blue;
  std::unordered_set<int> occupied;
};

static int key(Point p, int size) { return p.first * (size + 1) + p.second; }

static Point parse_cell(const std::string &s) {
  size_t i = 0;
  int col = 0;
  while (i < s.size() && s[i] >= 'a' && s[i] <= 'z') {
    col = col * 26 + (s[i] - 'a' + 1);
    i++;
  }
  if (i == 0 || i == s.size())
    throw std::runtime_error("bad cell");
  for (size_t j = i; j < s.size(); j++)
    if (s[j] < '0' || s[j] > '9')
      throw std::runtime_error("bad cell");
  int row = std::stoi(s.substr(i));
  return {col, row};
}

static std::string cell(Point p) {
  int col = p.first;
  std::string letters;
  while (col > 0) {
    col--;
    letters.push_back(char('a' + col % 26));
    col /= 26;
  }
  std::reverse(letters.begin(), letters.end());
  return letters + std::to_string(p.second);
}

static Position parse_position(const std::string &input) {
  size_t hash = input.find('#');
  std::string frag = hash == std::string::npos ? input : input.substr(hash + 1);
  size_t marker = frag.find("c1,");
  if (marker == std::string::npos || marker == 0)
    throw std::runtime_error("bad position");
  Position out;
  out.size = std::stoi(frag.substr(0, marker));
  std::string stream = frag.substr(marker + 3);
  bool red = true;
  for (size_t i = 0; i < stream.size();) {
    if (stream.compare(i, 2, ":p") == 0) {
      i += 2;
    } else {
      size_t start = i;
      while (i < stream.size() && stream[i] >= 'a' && stream[i] <= 'z')
        i++;
      while (i < stream.size() && stream[i] >= '0' && stream[i] <= '9')
        i++;
      Point p = parse_cell(stream.substr(start, i - start));
      (red ? out.red : out.blue).push_back(p);
      out.occupied.insert(key(p, out.size));
    }
    red = !red;
  }
  out.red_to_play = red;
  return out;
}

static Point transform(Point p, bool swap) {
  return swap ? Point{p.second, p.first} : p;
}
static Point place(Point p, int size, bool top_right) {
  return top_right ? Point{size + 1 - p.second, size + 1 - p.first}
                   : Point{p.second, p.first};
}

static std::vector<Point> variant(const std::vector<Point> &src, int size,
                                  bool swap, bool top_right) {
  std::vector<Point> out;
  for (Point p : src)
    out.push_back(place(transform(p, swap), size, top_right));
  return out;
}

static bool subset(const std::vector<Point> &points,
                   const std::unordered_set<int> &stones, int size) {
  for (Point p : points)
    if (!stones.count(key(p, size)))
      return false;
  return true;
}
static bool disjoint(const std::vector<Point> &points,
                     const std::unordered_set<int> &occupied, int size) {
  for (Point p : points)
    if (occupied.count(key(p, size)))
      return false;
  return true;
}

struct RuleContext {
  std::unordered_set<int> dead;
  std::unordered_map<int, Point> canonical_moves;
};

static RuleContext rule_context(const Position &pos) {
  const std::vector<Point> dead_red_anchors{{4, 2}};
  const std::vector<Point> dead_blue_anchors{{2, 3}};
  const std::vector<Point> dead_region{{1, 1}, {2, 1}, {3, 1}, {4, 1},
                                       {1, 2}, {2, 2}, {3, 2}};
  const std::vector<Point> equivalence_red_anchors{{4, 2}, {4, 3}};
  const std::vector<Point> equivalence_blue_anchors{{3, 3}};
  const std::vector<Point> equivalence_required_empty{
      {1, 1}, {2, 1}, {3, 1}, {4, 1}, {1, 2}, {2, 2}, {3, 2}, {1, 3}, {2, 3}};
  std::unordered_set<int> redset, blueset;
  for (Point p : pos.red)
    redset.insert(key(p, pos.size));
  for (Point p : pos.blue)
    blueset.insert(key(p, pos.size));
  RuleContext out;
  for (bool swap : {false, true})
    for (bool top_right : {false, true}) {
      auto rule_red = variant(swap ? dead_blue_anchors : dead_red_anchors,
                              pos.size, swap, top_right);
      auto rule_blue = variant(swap ? dead_red_anchors : dead_blue_anchors,
                               pos.size, swap, top_right);
      auto rule_dead = variant(dead_region, pos.size, swap, top_right);
      if (subset(rule_red, redset, pos.size) &&
          subset(rule_blue, blueset, pos.size) &&
          disjoint(rule_dead, pos.occupied, pos.size))
        for (Point p : rule_dead)
          out.dead.insert(key(p, pos.size));

      rule_red =
          variant(swap ? equivalence_blue_anchors : equivalence_red_anchors,
                  pos.size, swap, top_right);
      rule_blue =
          variant(swap ? equivalence_red_anchors : equivalence_blue_anchors,
                  pos.size, swap, top_right);
      auto rule_empty =
          variant(equivalence_required_empty, pos.size, swap, top_right);
      if (subset(rule_red, redset, pos.size) &&
          subset(rule_blue, blueset, pos.size) &&
          disjoint(rule_empty, pos.occupied, pos.size)) {
        Point loser = place(transform({2, 3}, swap), pos.size, top_right);
        Point winner = place(transform({3, 2}, swap), pos.size, top_right);
        out.canonical_moves[key(loser, pos.size)] = winner;
      }
    }

  const std::vector<Point> &moving_stones =
      pos.red_to_play ? pos.red : pos.blue;
  auto add_equivalence = [&](Point loser, Point winner,
                             std::initializer_list<Point> required_empty) {
    for (Point point : required_empty)
      if (pos.occupied.count(key(point, pos.size)))
        return;
    out.canonical_moves[key(loser, pos.size)] = winner;
  };
  for (Point anchor : moving_stones) {
    int col = anchor.first, row = anchor.second, size = pos.size;
    if (pos.red_to_play && row == 3 && col <= size - 2)
      add_equivalence({col, 2}, {col + 1, 2},
                      {{col, 2}, {col + 1, 2}, {col, 1}, {col + 1, 1},
                       {col + 2, 1}});
    if (pos.red_to_play && row == size - 2 && col >= 3)
      add_equivalence({col, size - 1}, {col - 1, size - 1},
                      {{col, size - 1}, {col - 1, size - 1}, {col, size},
                       {col - 1, size}, {col - 2, size}});
    if (!pos.red_to_play && col == 3 && row <= size - 2)
      add_equivalence({2, row}, {2, row + 1},
                      {{2, row}, {2, row + 1}, {1, row}, {1, row + 1},
                       {1, row + 2}});
    if (!pos.red_to_play && col == size - 2 && row >= 3)
      add_equivalence({size - 1, row}, {size - 1, row - 1},
                      {{size - 1, row}, {size - 1, row - 1}, {size, row},
                       {size, row - 1}, {size, row - 2}});
  }
  return out;
}

static bool normalize_move(Point &move, const Position &pos,
                           const RuleContext &rules) {
  int move_key = key(move, pos.size);
  if (pos.occupied.count(move_key) || rules.dead.count(move_key))
    return false;
  auto mapped = rules.canonical_moves.find(move_key);
  for (int remaining = pos.size; mapped != rules.canonical_moves.end();
       remaining--) {
    if (remaining == 0)
      throw std::runtime_error("canonical move cycle");
    move = mapped->second;
    mapped = rules.canonical_moves.find(key(move, pos.size));
  }
  return true;
}

static inline std::string serialize_child(const Position &pos, Point move) {
  std::vector<Point> red = pos.red, blue = pos.blue;
  (pos.red_to_play ? red : blue).push_back(move);
  std::sort(red.begin(), red.end());
  std::sort(blue.begin(), blue.end());
  size_t ri = 0, bi = 0;
  bool side_red = true;
  std::string stream;
  while (ri < red.size() || bi < blue.size()) {
    if (side_red)
      stream += ri < red.size() ? cell(red[ri++]) : ":p";
    else
      stream += bi < blue.size() ? cell(blue[bi++]) : ":p";
    side_red = !side_red;
  }
  bool next_red = !pos.red_to_play;
  if (side_red != next_red)
    stream += ":p";
  return "https://hexworld.org/board/#" + std::to_string(pos.size) + "c1," +
         stream;
}
