#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using Bytes = std::vector<uint8_t>;
using Pair = std::pair<int, int>;

constexpr int kFractionBits = 10;
constexpr int kFractionLimit = 1 << kFractionBits;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

class Reader {
public:
  explicit Reader(Bytes bytes) : bytes(std::move(bytes)) {}

  uint8_t u8() {
    require(offset < bytes.size(), "truncated encoder input");
    return bytes[offset++];
  }

  int8_t i8() { return (int8_t)u8(); }

  uint16_t u16() {
    uint16_t value = u8();
    value |= (uint16_t)u8() << 8;
    return value;
  }

  uint32_t u32() {
    uint32_t value = 0;
    for (int i = 0; i < 4; i++)
      value |= (uint32_t)u8() << (8 * i);
    return value;
  }

  Bytes take(size_t count) {
    require(count <= bytes.size() - offset, "truncated encoder input");
    Bytes out(bytes.begin() + (ptrdiff_t)offset, bytes.begin() + (ptrdiff_t)(offset + count));
    offset += count;
    return out;
  }

  bool done() const { return offset == bytes.size(); }

private:
  Bytes bytes;
  size_t offset = 0;
};

static void append_u16(Bytes &out, uint16_t value) {
  out.push_back((uint8_t)value);
  out.push_back((uint8_t)(value >> 8));
}

static void append_u32(Bytes &out, size_t value) {
  require(value <= std::numeric_limits<uint32_t>::max(), "bundle field exceeds u32 range");
  for (int i = 0; i < 4; i++)
    out.push_back((uint8_t)(value >> (8 * i)));
}

static void append(Bytes &out, const Bytes &tail) { out.insert(out.end(), tail.begin(), tail.end()); }

static Bytes pack_bitplanes(const std::vector<int> &values, int bits) {
  Bytes out((values.size() * (size_t)bits + 7) / 8, 0);
  size_t offset = 0;
  for (int bit = bits - 1; bit >= 0; bit--)
    for (int value : values) {
      out[offset / 8] |= (uint8_t)(((value >> bit) & 1) << (offset % 8));
      offset++;
    }
  return out;
}

struct Entry {
  Bytes key;
  bool exact;
  int tenuki;
  std::vector<std::pair<Pair, int>> cells;
};

static Pair key_point(uint8_t code) { return {code & 7, (code >> 3) - 8}; }

constexpr int kLevels = 174;
struct Grid {
  Bytes nearest;
  std::array<int, kLevels> levels;
};
using Grids = std::array<Grid, 64>;

static const Grid &cell_grid(const Grids &grids, uint32_t row, uint32_t cell, int state) {
  uint32_t x = (row << 16) | cell;
  x = (x ^ (x >> 16)) * 0x7feb352du;
  uint32_t phase = ((x ^ (x >> 15)) * 0x846ca68bu) >> 26;
  return grids[(phase + 28 * state) & 63];
}

static std::vector<Entry> read_entries(uint32_t &corpus_count, Grids &grids) {
  Bytes input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  Reader reader(std::move(input));
  require(reader.take(3) == Bytes({'H', 'P', 'I'}), "bad encoder input magic");
  uint32_t count = reader.u32();
  corpus_count = reader.u32();
  for (auto &grid : grids) {
    grid.nearest = reader.take(1001);
    for (int &level : grid.levels)
      level = reader.u16();
  }
  std::vector<Entry> entries;
  entries.reserve(count);
  for (uint32_t i = 0; i < count; i++) {
    Entry entry;
    entry.key = reader.take(reader.u8());
    require(!entry.key.empty(), "empty pattern key");
    entry.exact = reader.u8();
    entry.tenuki = reader.u16();
    require(entry.tenuki < kFractionLimit, "tenuki fraction outside u10 range");
    uint16_t cell_count = reader.u16();
    entry.cells.reserve(cell_count);
    for (uint16_t j = 0; j < cell_count; j++) {
      Pair pair{reader.i8(), reader.i8()};
      int value = reader.u16();
      require(value < kFractionLimit, "stone fraction outside u10 range");
      entry.cells.emplace_back(pair, value);
    }
    std::sort(entry.cells.begin(), entry.cells.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    for (size_t j = 1; j < entry.cells.size(); j++)
      require(entry.cells[j - 1].first != entry.cells[j].first,
              "duplicate pattern coordinate");
    entries.push_back(std::move(entry));
  }
  require(reader.done(), "trailing encoder input");
  std::sort(entries.begin(), entries.end(),
            [](const Entry &a, const Entry &b) { return a.key < b.key; });
  return entries;
}

constexpr int kBins = 5;
constexpr int kTypes = 2 * kBins;
constexpr int kTriples = kTypes * kTypes * kTypes;
constexpr int kSpans = kBins * kBins * kBins;
constexpr int kContexts = kTypes * kBins;
constexpr int kSpecial = 999;
constexpr int kHalfRange = kFractionLimit / 2;
constexpr int kLowBits = 4;
constexpr int kSymbols = kLevels + kFractionLimit - kSpecial;
constexpr int kMaxBits = 10;

static int distance(Pair a, Pair b) {
  int q = a.first - b.first, r = a.second - b.second;
  return q * q + r * r + q * r;
}

static int bin(int d) { return (d > 1) + (d > 3) + (d > 4) + (d > 7); }

struct Cell {
  int shape, context, value;
};

struct Row {
  int center;
  bool exact;
  std::vector<Cell> cells;
};

// Break distance ties by key order. Missing stones use type eight and maximal gaps.
static Cell describe(const Bytes &key, Pair point, int value) {
  std::array<std::pair<int, int>, 3> nearest;
  nearest.fill({10, 0});
  for (int i = 1; i < (int)key.size(); i++) {
    int d = distance(point, key_point(key[i]));
    if (!d) {
      nearest.fill({10, 0});
      break;
    }
    if (d >= nearest.back().first)
      continue;
    nearest[2] = {d, i};
    if (nearest[2] < nearest[1])
      std::swap(nearest[1], nearest[2]);
    if (nearest[1] < nearest[0])
      std::swap(nearest[0], nearest[1]);
  }
  auto type = [&](int i) {
    int index = nearest[i].second;
    return bin(nearest[i].first) * 2 + (index && index <= (key[0] & 15));
  };
  auto span = [&](int i, int j) {
    int a = nearest[i].second, b = nearest[j].second;
    return b ? bin(distance(key_point(key[a]), key_point(key[b]))) : kBins - 1;
  };
  int triple = (type(0) * kTypes + type(1)) * kTypes + type(2);
  int spans = (span(0, 1) * kBins + span(0, 2)) * kBins + span(1, 2);
  return {triple * kSpans + spans, type(0) * kBins + type(1) / 2, value};
}

// Symmetry reduction can leave holes in an otherwise radial mask.
static uint8_t geometry(const Entry &entry, const std::set<Pair> &points, Bytes &masks) {
  Bytes mask((points.size() + 7) / 8);
  int radius = 0, excluded = 8;
  size_t i = 0, j = 0;
  for (const auto &p : points) {
    int nearest = 8;
    for (size_t k = 1; k < entry.key.size(); k++)
      nearest = std::min(nearest, distance(p, key_point(entry.key[k])));
    if (j < entry.cells.size() && entry.cells[j].first == p) {
      j++;
      mask[i / 8] |= 1 << (i % 8);
      radius = std::max(radius, nearest);
      if (!nearest)
        excluded = 0;
    } else if (nearest > 0) {
      excluded = std::min(excluded, nearest);
    }
    i++;
  }
  if (radius < excluded)
    return radius;
  append(masks, mask);
  return 255;
}

static int predict(int center, int bias) {
  return std::min(kSpecial - 1, (center * (128 + bias) + 2) >> 2);
}

static Bytes fit(std::vector<Row> &rows, std::vector<int8_t> &bias) {
  for (int pass = 0; pass < 3; pass++) {
    std::vector<std::vector<int8_t>> samples(bias.size());
    for (const auto &row : rows) {
      for (auto cell : row.cells) {
        if (cell.value >= kSpecial)
          continue;
        int b = (int)std::round(4.0 * cell.value / row.center) - 128;
        samples[cell.shape].push_back(std::clamp(b, -128, 127));
      }
    }
    for (size_t k = 0; k < bias.size(); k++) {
      auto &values = samples[k];
      if (values.empty())
        continue;
      auto mid = values.begin() + values.size() / 2;
      std::nth_element(values.begin(), mid, values.end());
      bias[k] = *mid;
    }
    if (pass == 2)
      break;

    for (auto &row : rows) {
      double numerator = 0, denominator = 0;
      for (auto cell : row.cells) {
        if (cell.value >= kSpecial)
          continue;
        int b = bias[cell.shape];
        int error = cell.value - predict(row.center, b);
        double slope = (128 + b) / 4.0;
        double weight = 1.0 / std::max(25, std::abs(error));
        numerator += weight * slope * error;
        denominator += weight * slope * slope;
      }
      if (denominator > 0)
        row.center = std::clamp(row.center + (int)std::round(numerator / denominator), 1, 31);
    }
  }

  Bytes table(kTriples);
  for (const auto &row : rows)
    for (auto cell : row.cells)
      table[cell.shape / kSpans] = 1;
  for (int i = 0; i < kTriples; i++) {
    if (table[i])
      table.insert(table.end(), bias.begin() + i * kSpans, bias.begin() + (i + 1) * kSpans);
  }
  return table;
}

struct Code {
  int bits, length;
};
using Counts = std::array<int, kSymbols>;
using Codes = std::array<Code, kSymbols>;

// Package-merge for length-limited Huffman codes.
static void build_codes(const Counts &counts, Codes &codes, Bytes &book) {
  struct Item {
    int weight, left, right;
  };
  std::vector<Item> items;
  std::vector<int> leaves;
  for (int s = 0; s < kSymbols; s++) {
    if (counts[s]) {
      leaves.push_back(items.size());
      items.push_back({counts[s], s, -1});
    }
  }
  if (leaves.size() <= 1) {
    // An unused context still occupies one full decoder table.
    append_u16(book, leaves.empty() ? 0 : items.front().left << 4);
    return;
  }
  auto cheaper = [&](int a, int b) { return items[a].weight < items[b].weight; };
  std::stable_sort(leaves.begin(), leaves.end(), cheaper);
  auto level = leaves;
  for (int depth = 1; depth < kMaxBits; depth++) {
    auto next = leaves;
    for (size_t i = 1; i < level.size(); i += 2) {
      int a = level[i - 1], b = level[i];
      next.push_back(items.size());
      items.push_back({items[a].weight + items[b].weight, a, b});
    }
    std::inplace_merge(next.begin(), next.begin() + leaves.size(), next.end(), cheaper);
    level.swap(next);
  }

  std::vector<int> uses(items.size());
  for (size_t i = 0; i < 2 * leaves.size() - 2; i++)
    uses[level[i]]++;
  for (size_t i = items.size(); i-- > leaves.size();) {
    uses[items[i].left] += uses[i];
    uses[items[i].right] += uses[i];
  }

  std::vector<std::pair<int, int>> order;
  for (int i : leaves)
    order.emplace_back(uses[i], items[i].left);
  std::sort(order.begin(), order.end());
  int start = 0;
  for (auto [length, symbol] : order) {
    codes[symbol] = {start >> (kMaxBits - length), length};
    append_u16(book, (symbol << 4) | length);
    start += 1 << (kMaxBits - length);
  }
}

struct BitWriter {
  Bytes bytes;
  size_t size = 0;

  void put(int bits, int length) {
    for (int bit = length - 1; bit >= 0; bit--, size++) {
      if (!(size & 7))
        bytes.push_back(0);
      bytes.back() |= ((bits >> bit) & 1) << (7 - (size & 7));
    }
  }
};

// Each level selects the next grid phase, so the optimal path needs no side stream.
// Use an exact row if the best score and all its ties cannot be retained.
static bool quantize(Row &row, uint32_t index, const Grids &grids, const std::vector<int8_t> &bias) {
  int best = -1;
  for (const auto &cell : row.cells)
    if (cell.value <= 1000)
      best = std::max(best, cell.value);

  struct Step {
    int from, level;
  };
  std::vector<std::array<Step, 16>> path(row.cells.size());
  constexpr int unreachable = std::numeric_limits<int>::max();
  std::array<int, 16> cost, next;
  cost.fill(unreachable);
  cost[0] = 0;
  for (size_t j = 0; j < row.cells.size(); j++) {
    int y = row.cells[j].value;
    if (y >= kSpecial)
      continue;
    int d = std::min(y, 1000 - y);
    int weight = d < 50 ? 9 : d < 100 ? 4 : d < 200 ? 2 : 1;
    next.fill(unreachable);
    for (int s = 0; s < 16; s++) {
      if (cost[s] == unreachable)
        continue;
      const auto &grid = cell_grid(grids, index, j, s);
      int nearest = grid.nearest[y];
      for (int k : {nearest, nearest - 1, nearest + 1}) {
        if (d <= 10 ? k != nearest : k <= 10 || k >= kLevels - 11)
          continue;
        int value = grid.levels[k];
        if (y == best ? value != best : value >= best)
          continue;
        int e = std::abs(value - y);
        if (e > 4 || (k != nearest && e > (d + 34) / 32))
          continue;
        int score = cost[s] + weight * (5 * e * e + 4 * e);
        int dest = (k + 3 * s) & 15;
        if (score < next[dest]) {
          next[dest] = score;
          path[j][dest] = {s, k};
        }
      }
    }
    cost = next;
  }

  int state = std::min_element(cost.begin(), cost.end()) - cost.begin();
  if (cost[state] == unreachable)
    return false;
  for (size_t j = row.cells.size(); j-- > 0;) {
    auto &cell = row.cells[j];
    if (cell.value >= kSpecial)
      continue;
    auto [from, level] = path[j][state];
    const auto &grid = cell_grid(grids, index, j, from);
    int prediction = predict(row.center, bias[cell.shape]);
    cell.value = (kLevels + level - grid.nearest[prediction]) % kLevels;
    state = from;
  }
  return true;
}

static void encode_cells(Bytes &out, std::vector<Row> &rows, const std::vector<int8_t> &bias,
                         const Grids &grids) {
  std::array<Counts, 2 * kContexts> counts{};
  std::vector<int> exact;
  for (size_t i = 0; i < rows.size(); i++) {
    auto &row = rows[i];
    row.exact = row.exact || !quantize(row, i, grids, bias);
    exact.push_back(row.exact);
    for (auto &cell : row.cells) {
      if (row.exact)
        cell.context += kContexts;
      int y = cell.value;
      if (y >= kSpecial) {
        cell.value = (kLevels + y - kSpecial) << kLowBits;
      } else if (row.exact) {
        int prediction = predict(row.center, bias[cell.shape]);
        cell.value = (kFractionLimit + kHalfRange + y - prediction) & (kFractionLimit - 1);
      } else {
        cell.value <<= kLowBits;
      }
      counts[cell.context][cell.value >> kLowBits]++;
    }
  }
  append(out, pack_bitplanes(exact, 1));
  std::array<Codes, 2 * kContexts> codes{};
  Bytes book;
  for (int c = 0; c < 2 * kContexts; c++)
    build_codes(counts[c], codes[c], book);
  append(out, book);
  Bytes lo, hi;
  BitWriter bits;
  for (const auto &row : rows) {
    size_t start = bits.size;
    for (auto cell : row.cells) {
      int symbol = cell.value >> kLowBits;
      auto code = codes[cell.context][symbol];
      bits.put(code.bits, code.length);
      if (row.exact && symbol < kLevels)
        bits.put(cell.value, kLowBits);
    }
    // Isolate the noisy low byte for gzip.
    size_t length = bits.size - start;
    lo.push_back(length);
    length >>= 8;
    while (length >= 128) {
      hi.push_back(128 | (length & 127));
      length >>= 7;
    }
    hi.push_back(length);
  }
  append(out, lo);
  append(out, hi);
  append(out, bits.bytes);
  out.resize(out.size() + 4); // Permit 32-bit reads for trailing zero-bit codes.
}

static Bytes encode(const std::vector<Entry> &entries, uint32_t corpus_count, const Grids &grids) {
  Bytes keys, previous;
  std::set<Pair> points;
  std::vector<Row> rows;
  std::vector<int> tenuki, centers;
  for (const auto &entry : entries) {
    size_t prefix = 0;
    while (prefix < previous.size() && prefix < entry.key.size() && previous[prefix] == entry.key[prefix])
      prefix++;
    keys.push_back(prefix);
    keys.insert(keys.end(), entry.key.begin() + prefix, entry.key.end());
    previous = entry.key;
    tenuki.push_back(entry.tenuki);
    Row row{std::clamp((entry.tenuki + 16) / 32, 1, 31), entry.exact, {}};
    row.cells.reserve(entry.cells.size());
    for (const auto &[point, score] : entry.cells) {
      points.insert(point);
      row.cells.push_back(describe(entry.key, point, score));
    }
    rows.push_back(std::move(row));
  }

  std::vector<int8_t> bias(kTriples * kSpans);
  Bytes table = fit(rows, bias);
  for (size_t i = 0; i < rows.size(); i++)
    centers.push_back((rows[i].center + 32 - (tenuki[i] >> 5)) & 31);

  Bytes out{'H', 'P', 'B'};
  append_u32(out, rows.size());
  append_u32(out, corpus_count);
  append_u32(out, keys.size());
  append(out, pack_bitplanes(tenuki, 10));
  append(out, pack_bitplanes(centers, 5));
  require(points.size() <= 0xffff, "too many pattern coordinates");
  append_u16(out, points.size());
  for (const auto &point : points) {
    out.push_back(point.first);
    out.push_back(point.second);
  }
  Bytes masks;
  for (const auto &entry : entries)
    out.push_back(geometry(entry, points, masks));
  append(out, masks);
  append(out, table);
  encode_cells(out, rows, bias, grids);
  append(out, keys);
  return out;
}

int main() {
  try {
    uint32_t corpus_count;
    Grids grids;
    const auto entries = read_entries(corpus_count, grids);
    Bytes output = encode(entries, corpus_count, grids);
    std::cout.write((const char *)output.data(), (std::streamsize)output.size());
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
