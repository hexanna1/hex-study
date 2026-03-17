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
  int tenuki;
  std::vector<std::pair<Pair, int>> cells;
};

static Pair key_point(uint8_t code) { return {code & 7, (code >> 3) - 8}; }

static std::vector<Entry> read_entries(uint32_t &corpus_count) {
  Bytes input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  Reader reader(std::move(input));
  require(reader.take(3) == Bytes({'H', 'P', 'I'}), "bad encoder input magic");
  uint32_t count = reader.u32();
  corpus_count = reader.u32();
  std::vector<Entry> entries;
  entries.reserve(count);
  for (uint32_t i = 0; i < count; i++) {
    Entry entry;
    entry.key = reader.take(reader.u8());
    require(!entry.key.empty(), "empty pattern key");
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
constexpr int kHighs = kFractionLimit >> kLowBits;
constexpr int kSymbols = kHighs + kFractionLimit - kSpecial;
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
  std::vector<Cell> cells;
};

// The three nearest stones through squared distance nine, in key order
// within a tie. A vacant slot has type eight and maximal pair distances.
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

// Most rows contain exactly the unoccupied points within a radius. For an
// orbit-reduced or partial row, preserve its actual coordinates verbatim.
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

// Fit one scale per row and a median multiplier per neighborhood. Only
// integer predictors enter the decoder. Every score has an exact residual.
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

    // One robust least-squares step downweights unusually good or bad moves.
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

  // Store only blocks for attainable triples of stone types.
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

// Split near half the probability mass. Each branch must still have room
// for all its symbols under the decoder's fixed lookahead.
static void partition(const Counts &counts, const Bytes &order, int lo, int hi,
                      int bits, int length, Codes &codes, Bytes &book) {
  if (lo + 1 == hi) {
    int symbol = order[lo];
    codes[symbol] = {bits, length};
    append_u16(book, (symbol << 4) | length);
    return;
  }
  int cap = 1 << (kMaxBits - length - 1);
  int balance = 0;
  for (int i = lo; i < hi; i++)
    balance += counts[order[i]];
  int mid = lo;
  while (mid + 1 < hi && balance > counts[order[mid]])
    balance -= 2 * counts[order[mid++]];
  mid = std::clamp(mid, std::max(lo + 1, hi - cap), std::min(hi - 1, lo + cap));
  partition(counts, order, lo, mid, 2 * bits, length + 1, codes, book);
  partition(counts, order, mid, hi, 2 * bits + 1, length + 1, codes, book);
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

static void encode_cells(Bytes &out, std::vector<Row> &rows, const std::vector<int8_t> &bias) {
  // Prefix-code the high bits. The low four bits are nearly uniform.
  // Saturated values and proof markers have their own symbols.
  std::array<Counts, kContexts> counts{};
  for (auto &row : rows) {
    for (auto &cell : row.cells) {
      int y = cell.value;
      if (y >= kSpecial)
        cell.value = (kHighs + y - kSpecial) << kLowBits;
      else {
        int delta = y - predict(row.center, bias[cell.shape]);
        cell.value = (kFractionLimit + kHalfRange + delta) & (kFractionLimit - 1);
      }
      counts[cell.context][cell.value >> kLowBits]++;
    }
  }
  std::array<Codes, kContexts> codes{};
  Bytes book;
  for (int c = 0; c < kContexts; c++) {
    Bytes order;
    for (int symbol = 0; symbol < kSymbols; symbol++)
      if (counts[c][symbol])
        order.push_back(symbol);
    if (order.empty())
      order.push_back(0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return counts[c][a] > counts[c][b];
    });
    partition(counts[c], order, 0, (int)order.size(), 0, 0, codes[c], book);
  }
  append(out, book);
  Bytes lo, hi;
  BitWriter bits;
  for (const auto &row : rows) {
    size_t start = bits.size;
    for (auto cell : row.cells) {
      int symbol = cell.value >> kLowBits;
      auto code = codes[cell.context][symbol];
      bits.put(code.bits, code.length);
      if (symbol < kHighs)
        bits.put(cell.value, kLowBits);
    }
    // Keep the noisy low byte separate. The upper part is a varint so
    // even a row with all 65,535 coordinates can be addressed.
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

static Bytes encode(const std::vector<Entry> &entries, uint32_t corpus_count) {
  Bytes keys, previous;
  std::set<Pair> points;
  std::vector<Row> rows;
  std::vector<int> tenuki, centers;
  size_t cell_count = 0;
  for (const auto &entry : entries) {
    size_t prefix = 0;
    while (prefix < previous.size() && prefix < entry.key.size() && previous[prefix] == entry.key[prefix])
      prefix++;
    keys.push_back(prefix);
    keys.insert(keys.end(), entry.key.begin() + prefix, entry.key.end());
    previous = entry.key;
    tenuki.push_back(entry.tenuki);
    Row row{std::clamp((entry.tenuki + 16) / 32, 1, 31), {}};
    row.cells.reserve(entry.cells.size());
    for (const auto &[point, score] : entry.cells) {
      points.insert(point);
      row.cells.push_back(describe(entry.key, point, score));
    }
    cell_count += row.cells.size();
    rows.push_back(std::move(row));
  }

  std::vector<int8_t> bias(kTriples * kSpans);
  Bytes table = fit(rows, bias);
  for (size_t i = 0; i < rows.size(); i++)
    centers.push_back((rows[i].center + 32 - (tenuki[i] >> 5)) & 31);

  Bytes out{'H', 'P', 'B'};
  append_u32(out, rows.size());
  append_u32(out, corpus_count);
  append_u32(out, cell_count);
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
  encode_cells(out, rows, bias);
  append(out, keys);
  return out;
}

int main() {
  try {
    uint32_t corpus_count;
    const auto entries = read_entries(corpus_count);
    Bytes output = encode(entries, corpus_count);
    std::cout.write((const char *)output.data(), (std::streamsize)output.size());
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
