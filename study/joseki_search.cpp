#include "search.h"

#include <array>
#include <deque>
#include <queue>

// The private search has one node per physical board. A corner comparison
// references its children without adding a strong-play vote to their parent.
constexpr int horizon = 17;
// At 20, losing about .035 of a stone halves the allocation on a long line.
constexpr double concentration = 20;
constexpr double ply_discount = .85;
constexpr double tenuki_discount = .125;
constexpr Point elsewhere{0, 0};

struct Group;

struct Move {
  Point local;
  Node *board = nullptr;
  double fixed_factor = 0;
  double fraction = 0;
  Group *next = nullptr;
};

struct Context {
  double weight = 0;
  int id = -1;
};

struct Group {
  Node *board = nullptr;
  Node *proxy = nullptr;
  std::vector<Move> moves;
  std::array<Context, 2> paths{}; // after local, after tenuki
  bool ready = false;

  double weight() const { return std::max(paths[0].weight, paths[1].weight); }

  void score() {
    auto value = [&](double red) {
      double p = std::clamp(board->ply % 2 ? 1 - red : red, 1e-6, 1 - 1e-6);
      return std::log(p / (1 - p));
    };
    double base = value(proxy->raw);
    double scale = 0;
    for (auto &move : moves) {
      move.fraction = std::max(0., value(move.board->red) - base);
      scale = std::max(scale, move.fraction);
    }
    if (scale > 0)
      for (auto &move : moves)
        move.fraction /= scale;
    auto better = [](const Move &a, const Move &b) { return a.fraction > b.fraction; };
    if (!std::is_sorted(moves.begin(), moves.end(), better))
      std::stable_sort(moves.begin(), moves.end(), better);
  }
};

// A comparison starts with all its probes. Subsequent work starts one
// unrestricted PUCT descent at a candidate, including an unplayable tenuki.
struct Task {
  double priority;
  size_t serial;
  Group *group;
  Node *target;

  Task(size_t serial, Group *group, Node *target = nullptr)
    : serial(serial), group(group), target(target) {
    priority = current_priority();
  }

  double current_priority() const {
    if (target)
      return group->weight() / (1 + target->visits);
    // Compare every start before refining individual replies.
    return group->board->ply <= 3 ? std::numeric_limits<double>::infinity() : group->weight();
  }

  bool operator<(const Task &other) const {
    return priority == other.priority ? serial > other.serial : priority < other.priority;
  }
};

struct Joseki {
  Search search;
  bool acute;
  int size;
  std::unordered_map<Node *, Group> groups;
  std::array<std::vector<Group *>, horizon + 1> levels;
  std::deque<std::pair<std::string, Node **>> probes;

  Point local(Point p) const {
    return {size + 1 - p.second, acute ? size + 1 - p.first : p.first};
  }

  Point physical(Point p) const {
    return {acute ? size + 1 - p.second : p.second, size + 1 - p.first};
  }

  int distance(Point a, Point b) const {
    int x = a.first - b.first, y = a.second - b.second;
    return x*x + y*y + (acute ? x*y : -x*y);
  }

  bool inside(Point p) const { return distance(p, {1,1}) <= (acute ? 91 : 49); }

  Point pass(const Position &pos) const {
    // On smaller boards the obtuse corner can cover most of Blue's first
    // edge. Try the other goal edge if all the outside cells are occupied.
    for (int edge : {1, size}) {
      for (int i = 0; i < size; ++i) {
        int x = size / 2 + 1 + (i % 2 ? -(i + 1) / 2 : i / 2);
        Point p = pos.red_to_play ? Point{x, edge} : Point{edge, x};
        if (!inside(local(p)) && !pos.occupied.count(key(p, size)))
          return p;
      }
    }
    throw std::runtime_error("No pass proxy on the edge");
  }

  Group *group(Node *board) {
    auto [it, fresh] = groups.try_emplace(board);
    Group *g = &it->second;
    if (fresh) {
      g->board = board;
      levels[board->ply - 2].push_back(g);
    }
    return g;
  }

  void prepare(Group &g) {
    auto pos = parse_position(*g.board->position);
    Point proxy = pass(pos);
    Point outside{};
    if (g.board->ply > 2) {
      std::vector<Point> anchors;
      for (const auto &stones : {&pos.red, &pos.blue})
        for (Point p : *stones)
          if (inside(local(p)))
            anchors.push_back(local(p));
      g.board->load_policy();
      for (auto [id, prior] : g.board->policy) {
        Point p{id / (size + 1), id % (size + 1)};
        if (p == proxy)
          continue;
        Point q = local(p);
        if (!inside(q)) {
          if (outside == Point{})
            outside = p;
        } else if ((g.moves.empty() || prior >= 200) &&
                   std::any_of(anchors.begin(), anchors.end(), [&](Point a) { return distance(a, q) <= 7; })) {
          g.moves.push_back({q});
        }
        if (prior < 200 && !g.moves.empty() && outside != Point{})
          break;
      }
      // Include the study's hand-picked alternatives even below the policy cutoff.
      const double reply_factor = std::pow(.95, concentration);
      auto include = [&](Point p) {
        for (auto &move : g.moves)
          if (move.local == p) {
            move.fixed_factor = reply_factor;
            return;
          }
        g.moves.push_back({p, nullptr, reply_factor});
      };
      if (g.board->ply == 3 && !anchors.empty()) {
        if (acute && anchors.front() == Point{5,4})
          include({3,4});
        if (!acute && anchors.front() == Point{4,4}) {
          include({2,3});
          include({2,4});
          include({5,4});
          include({5,5});
        }
      }
      if (outside == Point{})
        throw std::runtime_error("No tenuki move outside the corner");
      g.moves.push_back({elsewhere});
    }
    probes.emplace_back(serialize_child(pos, proxy), &g.proxy);
    for (auto &move : g.moves) {
      Point p = move.local == elsewhere ? outside : physical(move.local);
      probes.emplace_back(serialize_child(pos, p), &move.board);
    }
  }

  // Propagate the strongest incoming line once per refresh, in ply order.
  // The previous move affects eligibility only. Both histories use one scale.
  std::vector<Context *> refresh() {
    std::vector<Context *> ranked;
    for (auto &level : levels)
      for (auto *g : level)
        g->paths = {};
    levels[0].front()->paths[0].weight = 1;
    for (int d = 0; d <= horizon; ++d) {
      for (Group *g : levels[d]) {
        if (!g->ready || !g->weight())
          continue;
        // All incoming weights are final for this refresh. Count the two
        // tenuki histories separately, just as publication does.
        for (auto &path : g->paths)
          if (path.weight)
            ranked.push_back(&path);
        g->score();
        int rank = 0;
        for (auto &move : g->moves) {
          Group *previous = move.next;
          move.next = nullptr;
          bool tenuki = move.local == elsewhere;
          if (d == horizon || (!move.fixed_factor && move.fraction < (tenuki ? .925 : .85)))
            continue;
          double factor = move.fixed_factor;
          if (!factor) {
            // Flatten early differences. Halve attention at each rank
            // outside the leading local alternatives.
            factor = std::pow(move.fraction, concentration * (d + 1.) / (d + 2.));
            if (tenuki)
              factor *= tenuki_discount;
            else
              factor = std::ldexp(factor, -std::max(0, ++rank - std::max(2, 6 - d)));
          }
          double parent = tenuki ? g->paths[0].weight : g->weight();
          if (!parent)
            continue;
          move.next = previous ? previous : group(move.board);
          double &weight = move.next->paths[tenuki].weight;
          weight = std::max(weight, parent * ply_discount * factor);
        }
      }
    }
    return ranked;
  }

  // Expanding a corner group competes with refining the comparisons above
  // it. Rebuild the queue periodically so changed winrates can redirect work.
  std::vector<Context *> run(int width, int target) {
    std::vector<Task> blocked;
    for (;;) {
      auto ranked = refresh();
      int available = std::max(0, int(ranked.size()) - 1); // exclude setup
      std::cout << '+' << available << '\n';
      if (available >= target)
        return ranked;

      // Reserve the best expansion each round. Even on a sparse frontier,
      // repeated refinement alone cannot keep the study running indefinitely.
      std::vector<Task> tasks;
      tasks.reserve(search.nodes.size());
      int frontier = 0;
      size_t first = 0;
      for (auto &level : levels) {
        for (Group *g : level) {
          if (!g->weight())
            continue;
          if (g->ready) {
            for (auto &move : g->moves)
              tasks.emplace_back(tasks.size(), g, move.board);
          } else {
            tasks.emplace_back(tasks.size(), g);
            if (!frontier || tasks[first] < tasks.back())
              first = tasks.size() - 1;
            ++frontier;
          }
        }
      }
      if (!frontier)
        return ranked;
      Group *pending = tasks[first].group;
      tasks[first] = tasks.back();
      tasks.pop_back();
      // Heapify once. Serial numbers preserve the tie-break across the swap.
      std::priority_queue<Task> queue(std::less<Task>{}, std::move(tasks));
      prepare(*pending);
      // Limit the refresh interval as the book grows. A complete comparison
      // may add two histories, and updated estimates may remove others.
      int opened = 0;
      size_t start = search.nodes.size();
      size_t stop = start + std::max<size_t>(width, start / 10);
      while (search.nodes.size() < stop || pending) {
        search.batch.clear();
        blocked.clear();
        while (int(search.batch.size()) < width) {
          if (pending) {
            auto &[position, slot] = probes.front();
            auto found = search.nodes.find(position);
            if (found == search.nodes.end()) {
              *slot = search.add(position, pending->board->ply + 1);
              search.batch.emplace_back(*slot, Path{});
            } else
              *slot = &found->second;
            probes.pop_front();
            if (probes.empty()) {
              pending->ready = true;
              pending = nullptr;
              --frontier;
              if (++opened == 1000)
                stop = search.nodes.size();
            }
            continue;
          }
          if (queue.empty() || search.nodes.size() >= stop)
            break;
          Task task = queue.top();
          queue.pop();
          if (!task.target) {
            pending = task.group;
            prepare(*pending);
            continue;
          }
          // Another descent may have reached this target by transposition.
          if (task.priority == task.current_priority()) {
            Path path;
            if (!search.walk(task.target, path)) {
              blocked.push_back(task);
              continue;
            }
          }
          task.priority = task.current_priority();
          queue.push(task);
        }
        if (!search.evaluate_batch())
          break;
        // Reprice immediately once all known comparisons are open. There
        // may be no eligible continuation left to discover.
        if (!frontier)
          break;
        for (Task task : blocked)
          queue.push(task);
      }
    }
  }

  void publish(std::vector<Context *> ranked, int limit) {
    // Reserve the setup and all starts. Every subsequent edge reduces the
    // weight, so the best K states have reachable parents even at transpositions.
    auto first_reply = ranked.begin() + 1 + levels[1].size();
    std::stable_sort(first_reply, ranked.end(), [](auto *a, auto *b) { return a->weight > b->weight; });
    int count = std::min(int(ranked.size()), limit + 1);
    for (int i = 0; i < count; ++i)
      ranked[i]->id = 0;
    int id = 0;
    for (auto &level : levels)
      for (Group *g : level)
        for (auto &path : g->paths)
          if (path.id >= 0)
            path.id = id++;
    std::cout << count << '\n';
    for (auto &level : levels) {
      for (Group *g : level) {
        for (int prev = 0; prev <= 1; ++prev) {
          if (g->paths[prev].id < 0)
            continue;
          std::cout << *g->board->position << ' ' << g->board->visits;
          for (auto &move : g->moves) {
            bool tenuki = move.local == elsewhere;
            int child = move.next && !(prev && tenuki) ? move.next->paths[tenuki].id : -1;
            if (tenuki || child >= 0)
              std::cout << ' ' << move.local.first << ' ' << move.local.second
                        << ' ' << move.fraction << ' ' << child;
          }
          std::cout << '\n';
        }
      }
    }
  }
};

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  try {
    Joseki study;
    char family;
    int width, visible, starts;
    std::istringstream config(read_line());
    config >> family >> study.size >> width >> visible >> starts;
    study.acute = family == 'A';
    study.search.size = study.size;
    study.search.strong_only = true;
    std::string position = read_line();
    Node root;
    root.position = &position;
    root.ply = 2;
    root.visits = 0;
    Group *setup = study.group(&root);
    for (int i = 0; i < starts; ++i) {
      Move move;
      std::istringstream row(read_line());
      row >> move.local.first >> move.local.second >> move.fixed_factor;
      setup->moves.push_back(move);
    }
    auto ranked = study.run(width, visible);
    std::cout << '\n' << std::flush;
    study.publish(std::move(ranked), visible);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
