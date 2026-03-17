#pragma once

#include "position_expand.h"

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>

static std::string read_line() {
  std::string line;
  char buffer[8192];
  while (std::fgets(buffer, sizeof(buffer), stdin)) {
    line += buffer;
    if (line.back() == '\n') {
      line.pop_back();
      return line;
    }
  }
  throw std::runtime_error("Missing search evaluation");
}

struct Node;

struct Candidate {
  int cell, prior;
};

struct Reply {
  Point move;
  double prior, weight;
  Node *child = nullptr;
  int visits = 0, strong = 0;
  bool blocked = false;
};

struct Node {
  const std::string *position;
  int ply, visits = 1, strong = 0;
  double raw, red, tried = 0;
  std::vector<Node *> parents;
  std::vector<Reply> choices;
  std::vector<Candidate> policy;
  bool terminal = false;
  bool dirty = false;
  bool more = false;
  int private_visits = 0, published = 0, seen_from = 0;

  void evaluate(const std::string &line, bool full = false) {
    constexpr size_t prefix = 6;
    if (line.empty()) {
      terminal = true;
      raw = red = ply % 2;
      return;
    }
    auto byte = [&](int offset) {
      auto digit = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
      return digit(line.at(2 * offset)) * 16 + digit(line.at(2 * offset + 1));
    };
    if (!full)
      raw = red = (byte(0) | byte(1) << 8 | byte(2) << 16) / 1e6;
    int count = byte(3) | byte(4) << 8;
    auto pos = parse_position(*position);
    auto rules = rule_context(pos);
    int stride = pos.size + 1;
    int pass = pos.size * pos.size;
    int bits = 1;
    while ((1 << bits) <= pass)
      ++bits;
    int packed = (count * bits + 7) / 8;
    int offset = 5 + packed;
    auto varint = [&]() {
      int value = 0;
      for (int shift = 0;; shift += 7) {
        int b = byte(offset++);
        value |= (b & 127) << shift;
        if (b < 128)
          return value;
      }
    };
    std::vector<bool> seen(stride * stride);
    policy.clear();
    more = false;
    policy.reserve(full ? count : prefix);
    int prior = 0, next = -1;
    int cursor = 5, available = count * bits - packed * 8;
    unsigned cells = 0;
    for (int i = 0; i < count; ++i) {
      if (next < i && 2 * offset < int(line.size()))
        next += varint();
      if (next == i) {
        int drop = varint();
        prior = i ? prior - drop : drop;
      }
      // Keep the original ranking even where priors round to zero. Corner
      // comparisons need the first eligible local and outside moves.
      if (!full && policy.size() == prefix) {
        more = true;
        break;
      }
      while (available < bits) {
        cells = (cells << 8) | byte(cursor++);
        available += 8;
      }
      available -= bits;
      int move = (cells >> available) & ((1 << bits) - 1);
      if (move == pass)
        continue;
      Point point = {move / pos.size + 1, move % pos.size + 1};
      if (!normalize_move(point, pos, rules))
        continue;
      int id = key(point, pos.size);
      if (!seen.at(id)) {
        policy.push_back({id, prior});
        seen[id] = true;
      }
    }
  }

  bool coverage() const {
    double share = .42 * std::pow(std::max(visits, 100) / 1000., -.08) / std::pow(ply, 1.25);
    return visits - 1 - strong < std::floor(share * visits);
  }

  void load_policy() {
    if (more) {
      std::cout << '?' << *position << std::endl;
      evaluate(read_line(), true);
    }
  }

  void offer_reply(int stride) {
    size_t rank = choices.size();
    // All unseen replies have the same value. Only the first can win.
    bool advance = !rank || choices.back().visits || choices.back().blocked;
    if (advance && rank == policy.size())
      load_policy();
    if (advance && rank < policy.size() && policy[rank].prior > 0) {
      double prior = policy[rank].prior / 1e6;
      int head = ply == 1 ? 4 : ply == 2 ? 3 : 2;
      while (head < int(policy.size()) && policy[head].prior >= 150000)
        head++;
      double weight = 1;
      if (int(rank) >= head)
        weight = std::pow(prior, 1. / 3) * std::pow(2., (head - int(rank)) / 4.);
      int id = policy[rank].cell;
      choices.push_back({{id / stride, id % stride}, prior, weight});
    }
  }

  int select(bool cover, bool replay) const {
    double n = strong + 1;
    double bonus = .5 * (.9 + .6 * std::log1p(n / 500)) * std::sqrt(n);
    double unseen = (ply % 2 ? 1 - red : red) - .1 * std::sqrt(tried);
    int best = -1;
    double high = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < int(choices.size()); i++) {
      const auto &edge = choices[i];
      if (edge.blocked || (!replay && edge.child && edge.child->policy.empty()))
        continue;
      double score;
      if (cover)
        score = edge.weight / (1 + edge.visits);
      else {
        double q = edge.child ? (ply % 2 ? 1 - edge.child->red : edge.child->red) : unseen;
        score = q + bonus * edge.prior / (1 + edge.strong);
      }
      if (score > high) {
        best = i;
        high = score;
      }
    }
    return best;
  }

  void backup() {
    double total = 0, correction = 0;
    for (const auto &edge : choices) {
      // In Hex, a move ending the game proves a win for its mover.
      if (edge.child && edge.child->terminal) {
        red = edge.child->red;
        return;
      }
      if (!edge.strong)
        continue;
      double x = edge.strong * edge.child->red;
      double sum = total + x;
      correction += total >= x ? (total - sum) + x : (x - sum) + total;
      total = sum;
    }
    red = (raw + (total + correction)) / (1 + strong);
  }
};

using Step = std::pair<Node *, int>;
using Path = std::vector<Step>;

struct Search {
  int size;
  bool strong_only = false;
  std::unordered_map<std::string, Node> nodes;
  std::vector<std::pair<Node *, double>> starts;
  std::vector<std::pair<Step, Node *>> blocked;
  std::vector<std::pair<Node *, Path>> batch;
  std::vector<std::vector<Node *>> dirty;

  Node *add(const std::string &position, int ply) {
    auto it = nodes.try_emplace(position).first;
    Node &node = it->second;
    node.position = &it->first;
    node.ply = ply;
    return &node;
  }

  bool walk(Node *node, Path &path, bool replay = false) {
    bool cover = !strong_only && node->coverage();
    for (;;) {
      if (!replay)
        node->offer_reply(size + 1);
      int i = node->select(cover, replay);
      if (i < 0)
        return false;
      auto &edge = node->choices[i];
      Node *child = edge.child;
      if (replay) {
        if (!child->visits)
          child->visits = 1;
        else if (!walk(child, path, true)) {
          edge.blocked = true;
          continue;
        }
      } else {
        bool fresh = false;
        if (!child) {
          auto position = serialize_child(parse_position(*node->position), edge.move);
          auto found = nodes.find(position);
          if (found == nodes.end()) {
            child = add(position, node->ply + 1);
            fresh = true;
          } else
            child = &found->second;
        }
        path.emplace_back(node, i);
        // A pending leaf already has an ID, but cannot be expanded until evaluated.
        if (fresh || child->policy.empty() || !walk(child, path)) {
          edge.blocked = true;
          blocked.emplace_back(path.back(), child);
          if (!fresh) {
            path.pop_back();
            continue;
          }
          batch.emplace_back(child, path);
        }
      }
      ++node->visits;
      ++edge.visits;
      if (!cover) {
        ++node->strong;
        ++edge.strong;
      }
      return true;
    }
  }

  static auto pick_root(std::vector<std::pair<Node *, double>> &roots) {
    auto weight = [](auto root) { return root.second / (1 + root.first->visits); };
    return std::max_element(roots.begin(), roots.end(), [&](auto a, auto b) {
      return weight(a) < weight(b);
    });
  }

  void select_batch(int count) {
    batch.clear();
    auto roots = starts;
    while (int(batch.size()) < count && !roots.empty()) {
      auto best = pick_root(roots);
      Path path;
      if (!walk(best->first, path))
        roots.erase(best);
    }
  }

  void mark(Node *node) {
    if (node->dirty)
      return;
    node->dirty = true;
    if (int(dirty.size()) <= node->ply)
      dirty.resize(node->ply + 1);
    dirty[node->ply].push_back(node);
  }

  void link(Step step, Node *child) {
    auto [node, i] = step;
    Reply &edge = node->choices[i];
    if (!edge.child) {
      edge.child = child;
      node->tried += edge.prior;
      child->parents.push_back(node);
    }
    mark(node);
  }

  void update() {
    for (const auto &[leaf, path] : batch) {
      Node *child = leaf;
      for (auto step = path.rbegin(); step != path.rend(); ++step) {
        link(*step, child);
        child = step->first;
      }
    }
    for (auto [step, child] : blocked) {
      auto [node, i] = step;
      auto &edge = node->choices[i];
      edge.blocked = false;
      // A winning board found through another parent (even within this
      // batch) proves the move without another expansion or search vote.
      if (!edge.child && child->terminal)
        link(step, child);
    }
    blocked.clear();
    // A transposition can change a parent outside the selected paths.
    for (int ply = int(dirty.size()) - 1; ply > 0; --ply) {
      for (Node *node : dirty[ply]) {
        node->dirty = false;
        double previous = node->red;
        node->backup();
        if (node->red != previous)
          for (Node *parent : node->parents)
            mark(parent);
      }
      dirty[ply].clear();
    }
  }

  bool evaluate_batch() {
    if (!batch.empty()) {
      for (const auto &entry : batch)
        std::cout << entry.first->ply << ' ' << *entry.first->position << '\n';
      std::cout << '\n' << std::flush;
      for (const auto &entry : batch)
        entry.first->evaluate(read_line());
    }
    update();
    return !batch.empty();
  }

  // A failed descent exhausts that edge permanently, even across transpositions.
  void allocate(int limit) {
    bool all = limit == int(nodes.size());
    for (auto &[key, node] : nodes) {
      node.private_visits = node.visits;
      if (all)
        continue;
      node.visits = node.strong = 0;
      for (auto &edge : node.choices) {
        edge.visits = edge.strong = 0;
        edge.blocked = !edge.child;
      }
    }
    if (all)
      return;
    auto roots = starts;
    for (auto &root : roots)
      root.first->visits = 1;
    Path path;
    int count = roots.size();
    while (count < limit && !roots.empty()) {
      auto best = pick_root(roots);
      if (walk(best->first, path, true))
        ++count;
      else
        roots.erase(best);
    }
  }

  bool core(Node *node, int threshold) {
    int count = 1;
    std::vector<Node *> pending{node};
    while (!pending.empty()) {
      Node *current = pending.back();
      pending.pop_back();
      for (const auto &edge : current->choices) {
        if (!edge.child || !edge.child->visits || edge.child->seen_from == node->published)
          continue;
        edge.child->seen_from = node->published;
        if (++count >= threshold)
          return true;
        pending.push_back(edge.child);
      }
    }
    return false;
  }

  void publish(int limit) {
    allocate(limit);
    int threshold = std::ceil(std::sqrt(limit));
    std::vector<Node *> order;
    order.reserve(limit);
    auto discover = [&](Node *node) {
      if (!node->published) {
        order.push_back(node);
        node->published = order.size();
      }
      return node->published;
    };
    for (auto &root : starts)
      discover(root.first);
    for (size_t i = 0; i < order.size(); ++i) {
      Node *node = order[i];
      std::cout << node->ply << ' ' << node->private_visits << ' ' << node->red << ' ' << core(node, threshold);
      for (auto &edge : node->choices)
        if (edge.child && edge.child->visits)
          std::cout << ' ' << cell(edge.move) << ' ' << edge.prior << ' ' << discover(edge.child);
      std::cout << '\n';
    }
    if (int(order.size()) != limit)
      throw std::runtime_error("Unreachable public opening nodes");
  }
};
