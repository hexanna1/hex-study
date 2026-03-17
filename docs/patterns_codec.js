window.HexPatternCodec = (() => {
  const { createMetricGrid, readAsciiMagic, readBitplaneValue, readUvarintAt } = window.HexStudyUI

  const BUNDLE_MAGIC = "HPB"
  const HEADER_SIZE = 15
  const PACKED_OPTIONAL_NULL = 1023
  const PACKED_DEAD_CELL = 1001
  const PACKED_CAPTURED_CELL = 1002
  const PACKED_KEY_COORD_MIN = -8
  const KEY_STONES = 6
  const KEY_BASE = 128
  // Six seven-bit coordinates and the count byte fit exactly in one Number.
  const KEY_COUNT_PLACE = KEY_BASE ** KEY_STONES

  function pointKey(q, r) { return `${q},${r}` }

  function pointsEqual(a, b) { return comparePoints(a, b) === 0 }

  function comparePoints(a, b) {
    if (a[0] !== b[0]) { return a[0] - b[0] }
    return a[1] - b[1]
  }

  function sortPoints(points) { return [...points].sort(comparePoints) }

  function comparePointLists(a, b) {
    const limit = Math.min(a.length, b.length)
    for (let i = 0; i < limit; i += 1) {
      const cmp = comparePoints(a[i], b[i])
      if (cmp !== 0) { return cmp }
    }
    return a.length - b.length
  }

  function comparePatterns(aPlus, aMinus, bPlus, bMinus) {
    const plusCmp = comparePointLists(aPlus, bPlus)
    if (plusCmp !== 0) { return plusCmp }
    return comparePointLists(aMinus, bMinus)
  }

  function oppositeColor(color) { return color === "red" ? "blue" : "red" }

  function parseInteger(text) {
    if (!/^-?[0-9]+$/.test(text)) { throw new Error(`Bad integer '${text}'`) }
    return Number.parseInt(text, 10)
  }

  function parsePointBlock(body) {
    if (body === "") { return [] }
    const points = []
    for (const token of body.split(":")) {
      const coordinates = token.split(",")
      if (coordinates.length !== 2) { throw new Error(`Bad point '${token}'`) }
      const [qText, rText] = coordinates
      const point = [parseInteger(qText), parseInteger(rText)]
      if (points.some((other) => comparePoints(other, point) === 0)) { throw new Error("Duplicate point in block") }
      points.push(point)
    }
    return sortPoints(points)
  }

  function readDelimitedBlock(text, startIndex, openChar, closeChar) {
    if (text[startIndex] !== openChar) { throw new Error(`Expected '${openChar}' at position ${startIndex}`) }
    const closeIndex = text.indexOf(closeChar, startIndex + 1)
    if (closeIndex < 0) { throw new Error(`Missing closing '${closeChar}'`) }
    return { points: parsePointBlock(text.slice(startIndex + 1, closeIndex)), nextIndex: closeIndex + 1 }
  }

  function assertNoCrossBlockOverlap(plusPoints, minusPoints) {
    const seen = new Set()
    for (const point of [...plusPoints, ...minusPoints]) {
      const key = pointKey(point[0], point[1])
      if (seen.has(key)) { throw new Error("Cross-block overlap is not allowed") }
      seen.add(key)
    }
  }

  function parsePattern(rawText) {
    const text = String(rawText || "").replace(/\s+/g, "")
    if (!text) { throw new Error("Empty pattern") }
    if (!text.startsWith("+")) { throw new Error("Pattern must use labeled notation and start with '+'") }
    const plusBlock = readDelimitedBlock(text, 1, "[", "]")
    if (text[plusBlock.nextIndex] !== "-") { throw new Error("Expected '-' after plus block") }
    const minusBlock = readDelimitedBlock(text, plusBlock.nextIndex + 1, "[", "]")
    if (minusBlock.nextIndex !== text.length) { throw new Error("Trailing characters after pattern") }
    assertNoCrossBlockOverlap(plusBlock.points, minusBlock.points)
    return { plus: plusBlock.points, minus: minusBlock.points }
  }

  function parseHashPattern(rawText) {
    const text = String(rawText || "").replace(/\s+/g, "")
    if (!text) { throw new Error("Empty hash pattern") }
    const plusBlock = readDelimitedBlock(text, 0, "(", ")")
    const minusBlock = readDelimitedBlock(text, plusBlock.nextIndex, "(", ")")
    if (minusBlock.nextIndex !== text.length) { throw new Error("Trailing characters after hash pattern") }
    assertNoCrossBlockOverlap(plusBlock.points, minusBlock.points)
    return { plus: plusBlock.points, minus: minusBlock.points }
  }

  function moveCountForStoneCounts(plusCount, minusCount) {
    const diff = labeledFamilyDiff(plusCount, minusCount)
    if (diff === null) {
      throw new Error("Pattern is not a supported labeled family under red-first play with at most one tenuki")
    }
    return plusCount + minusCount + (diff === -1 || diff === 2 ? 1 : 0)
  }

  const PATTERN_TRANSFORMS = [
    [1, 0, 0, 1],
    [0, -1, 1, 1],
    [-1, -1, 1, 0],
    [-1, 0, 0, -1],
    [0, 1, -1, -1],
    [1, 1, -1, 0],
    [1, 0, -1, -1],
    [0, -1, -1, 0],
    [-1, -1, 0, 1],
    [-1, 0, 1, 1],
    [0, 1, 1, 0],
    [1, 1, 0, -1],
  ]

  function applyTransformAx(point, transformId) {
    if (!(transformId >= 0 && transformId < 12)) { throw new Error(`Bad transform id: ${transformId}`) }
    const [a, b, c, d] = PATTERN_TRANSFORMS[transformId]
    return [a * point[0] + b * point[1], c * point[0] + d * point[1]]
  }

  function inverseTransformId(transformId) {
    if (transformId >= 0 && transformId < 6) { return (6 - transformId) % 6 }
    if (transformId >= 6 && transformId < 12) { return transformId }
    throw new Error(`Bad transform id: ${transformId}`)
  }

  function normalizeLabeledPoints(plus, minus) {
    const all = [...plus, ...minus]
    if (all.length === 0) { throw new Error("Pattern has no stones") }
    const anchor = all.reduce((best, point) => (comparePoints(point, best) < 0 ? point : best))
    const shift = (point) => [point[0] - anchor[0], point[1] - anchor[1]]
    return { plus: sortPoints(plus.map(shift)), minus: sortPoints(minus.map(shift)), anchor: [anchor[0], anchor[1]] }
  }

  function formatPointList(points) { return points.map((point) => `${point[0]},${point[1]}`).join(":") }

  function formatPattern(plus, minus) { return `+[${formatPointList(plus)}]-[${formatPointList(minus)}]` }

  function formatHashPattern(plus, minus) { return `(${formatPointList(plus)})(${formatPointList(minus)})` }

  function canonicalizeLabeledPattern(plus, minus) {
    let best = null
    for (let transformId = 0; transformId < 12; transformId += 1) {
      const plusT = plus.map((point) => applyTransformAx(point, transformId))
      const minusT = minus.map((point) => applyTransformAx(point, transformId))
      const normalized = normalizeLabeledPoints(plusT, minusT)
      if (best === null || comparePatterns(normalized.plus, normalized.minus, best.plus, best.minus) < 0) {
        best = {
          plus: normalized.plus,
          minus: normalized.minus,
          transformId,
          anchor: normalized.anchor,
        }
      }
    }
    return { ...best, pattern: formatPattern(best.plus, best.minus) }
  }

  function shiftPoints(points, dq, dr) { return points.map((point) => [point[0] + dq, point[1] + dr]) }

  function labeledFamilyDiff(plusCount, minusCount) {
    const diff = minusCount - plusCount
    return diff >= -1 && diff <= 2 ? diff : null
  }

  function inferBoardFromLabeledPattern(plus, minus) {
    const diff = labeledFamilyDiff(plus.length, minus.length)
    if (diff !== null) {
      return {
        toPlay: diff <= 0 ? "red" : "blue",
        red: sortPoints(diff <= 0 ? plus : minus),
        blue: sortPoints(diff <= 0 ? minus : plus),
        tenukiOwner: diff === -1 || diff === 2 ? "blue" : null,
      }
    }
    throw new Error("Pattern is not a supported labeled family under red-first play with at most one tenuki")
  }

  function assertPatternBundleSize(condition) {
    if (!condition) { throw new Error("Pattern bundle size mismatch") }
  }

  function keyDigit(place, q, r) {
    return place * KEY_BASE + ((r - PACKED_KEY_COORD_MIN) << 3) + q
  }

  function patternIndexForLookup(keys, { plus, minus }) {
    const count = plus.length + minus.length
    if (count > KEY_STONES) { return -1 }
    let key = plus.length | (minus.length << 4)
    for (const points of [plus, minus]) {
      for (const [q, r] of points) {
        if (q < 0 || q >= 8 || r < PACKED_KEY_COORD_MIN || r >= 8) { return -1 }
        key = keyDigit(key, q, r)
      }
    }
    key *= KEY_BASE ** (KEY_STONES - count)
    let lo = 0
    let hi = keys.length
    while (lo < hi) {
      const mid = (lo + hi) >>> 1
      const value = keys[mid]
      if (value === key) { return mid }
      if (value < key) lo = mid + 1
      else hi = mid
    }
    return -1
  }

  function patternForIndex(data, index) {
    const key = data.keys[index]
    const countByte = Math.floor(key / KEY_COUNT_PLACE)
    const plus = new Array(countByte & 15)
    const minus = new Array(countByte >> 4)
    let place = KEY_COUNT_PLACE
    for (const points of [plus, minus]) {
      for (let i = 0; i < points.length; i += 1) {
        place /= KEY_BASE
        const digit = Math.floor(key / place) & (KEY_BASE - 1)
        points[i] = `${digit & 7},${(digit >> 3) + PACKED_KEY_COORD_MIN}`
      }
    }
    return `+[${plus.join(":")}]-[${minus.join(":")}]`
  }

  function randomPatternForBucket(data, bucket, current) {
    const ranges = data?.randomRanges[bucket]
    const count = data?.randomCounts[bucket] || 0
    if (!count) { return null }
    function patternAtRank(rank) {
      for (const [start, length] of ranges) {
        if (rank < length) { return patternForIndex(data, start + rank) }
        rank -= length
      }
    }
    const rank = Math.floor(Math.random() * count)
    const pattern = patternAtRank(rank)
    if (count === 1 || pattern !== current) { return pattern }
    return patternAtRank((rank + 1 + Math.floor(Math.random() * (count - 1))) % count)
  }

  const PREFIX_BITS = 10
  const BINS = 5
  const TYPES = 2 * BINS
  const LEVELS = 174
  const metricGrid = createMetricGrid(153, 69)
  const CONTEXTS = TYPES * BINS
  const SPECIAL = 999

  function distanceBin(distance) {
    return (distance > 1) + (distance > 3) + (distance > 4) + (distance > 7)
  }

  function normalizeLoadedData(rawBuffer) {
    if (!(rawBuffer instanceof ArrayBuffer) || rawBuffer.byteLength < HEADER_SIZE) {
      throw new Error("Unsupported pattern data format")
    }
    const view = new DataView(rawBuffer)
    if (readAsciiMagic(view, 0, 3) !== BUNDLE_MAGIC) { throw new Error("Unsupported pattern data format") }
    const patternCount = view.getUint32(3, true)
    const corpusCount = view.getUint32(7, true)
    const keyStreamSize = view.getUint32(11, true)
    const centerOffset = HEADER_SIZE + Math.ceil(patternCount * 10 / 8)
    let off = centerOffset + Math.ceil(patternCount * 5 / 8)
    const pairCount = view.getUint16(off, true)
    off += 2
    const pairTable = []
    const distances = new Uint32Array(pairCount * KEY_BASE)
    for (let i = 0; i < pairCount; i += 1) {
      const q = view.getInt8(off++)
      const r = view.getInt8(off++)
      pairTable.push([q, r])
      for (let k = 0; k < KEY_BASE; k += 1) {
        const u = q - (k & 7)
        const v = r - ((k >>> 3) + PACKED_KEY_COORD_MIN)
        const dist = u * u + u * v + v * v
        distances[i * KEY_BASE + k] = dist === 0 ? -1 : dist > 9 ? 0 : 1 << (KEY_STONES * distanceBin(dist))
      }
    }
    const radii = new Uint8Array(rawBuffer, off, patternCount)
    off += patternCount
    const selectors = new Int32Array(patternCount)
    for (let i = 0; i < patternCount; i += 1) {
      const radius = radii[i]
      if (radius === 255) {
        selectors[i] = -off
        off += Math.ceil(pairCount / 8)
      } else if (radius) {
        selectors[i] = (1 << (KEY_STONES * (1 + distanceBin(radius)))) - 1
      }
    }
    const blocks = new Uint32Array(TYPES ** 3)
    let size = 0
    for (let i = 0; i < blocks.length; i += 1) {
      blocks[i] = size
      if (view.getUint8(off++)) size += BINS ** 3
    }
    const bias = new Int8Array(rawBuffer, off, size)
    off += size

    const exactRows = new Uint8Array(rawBuffer, off, Math.ceil(patternCount / 8))
    off += exactRows.length

    const table = new Uint16Array((2 * CONTEXTS) << PREFIX_BITS)
    for (let start = 0; start < table.length;) {
      const code = view.getUint16(off, true)
      off += 2
      const end = start + (1 << (PREFIX_BITS - (code & 15)))
      table.fill(code, start, end)
      start = end
    }
    const rowOffsets = new Uint32Array(patternCount)
    const bytes = new Uint8Array(rawBuffer)
    const lowOffset = off
    off += patternCount
    let bits = 0
    for (let i = 0; i < patternCount; i += 1) {
      rowOffsets[i] = bits
      const high = readUvarintAt(bytes, off)
      off = high.offset
      bits += bytes[lowOffset + i] | (high.value << 8)
    }
    const keyStreamOffset = rawBuffer.byteLength - keyStreamSize
    assertPatternBundleSize(off + Math.ceil(bits / 8) + 4 === keyStreamOffset)
    const keyStream = new Uint8Array(rawBuffer, keyStreamOffset, keyStreamSize)
    const keys = new Float64Array(patternCount)
    const randomRanges = { le4: [], "5": [], "6": [] }
    const randomCounts = { le4: 0, "5": 0, "6": 0 }
    let keyOffset = 0
    const keyBytes = new Uint8Array(KEY_STONES + 1)
    let bucket = null
    let rangeStart = 0
    for (let idx = 0; idx < patternCount; idx += 1) {
      const prefixLength = keyStream[keyOffset++]
      const countByte = prefixLength ? keyBytes[0] : keyStream[keyOffset]
      const keyLength = 1 + (countByte & 15) + (countByte >> 4)
      assertPatternBundleSize(keyLength <= keyBytes.length)
      for (let i = prefixLength; i < keyLength; i += 1) { keyBytes[i] = keyStream[keyOffset++] }
      let key = countByte
      for (let i = 1; i < keyLength; i += 1) {
        key = key * KEY_BASE + keyBytes[i]
      }
      keys[idx] = key * KEY_BASE ** (KEY_STONES + 1 - keyLength)
      if (prefixLength === 0) {
        const moveCount = moveCountForStoneCounts(countByte & 15, countByte >> 4)
        const nextBucket = moveCount <= 4 ? "le4" : String(moveCount)
        if (bucket !== nextBucket) {
          if (bucket !== null) {
            randomRanges[bucket].push([rangeStart, idx - rangeStart])
            randomCounts[bucket] += idx - rangeStart
          }
          bucket = nextBucket
          rangeStart = idx
        }
      }
    }
    if (bucket !== null) {
      randomRanges[bucket].push([rangeStart, patternCount - rangeStart])
      randomCounts[bucket] += patternCount - rangeStart
    }
    return {
      pattern_count: patternCount, corpus_count: corpusCount,
      view, keys, randomRanges, randomCounts, pairTable, distances,
      centerOffset, selectors, rowOffsets, blocks, bias, exactRows, table, valuesOffset: off,
      digits: new Uint8Array(KEY_STONES), spans: new Uint8Array(64).fill(BINS - 1),
      lastIndex: -1, lastEntry: null,
    }
  }

  // Five distance bins of six stones fit in one word.
  const RANKS = Array.from({ length: KEY_STONES + 1 }, (_, plusCount) => Uint8Array.from({ length: 33 }, (_, i) => {
    if (i === 32) return (KEY_STONES << 4) | (TYPES - 2)
    const rank = 31 - i
    const index = rank % KEY_STONES
    return (index << 4) | (Math.floor(rank / KEY_STONES) * 2) | (index < plusCount)
  }))

  function patternEntryForLookupInData(data, pattern) {
    if (!data) { return null }
    const entryIndex = patternIndexForLookup(data.keys, pattern)
    if (entryIndex < 0) { return null }
    if (data.lastIndex === entryIndex) { return data.lastEntry }
    const { view, digits, spans, distances, blocks, bias, table, pairTable, valuesOffset } = data
    const plusCount = pattern.plus.length
    const minusCount = pattern.minus.length
    const stoneCount = plusCount + minusCount
    for (let i = 0; i < stoneCount; i += 1) {
      const p = i < plusCount ? pattern.plus[i] : pattern.minus[i - plusCount]
      digits[i] = p[0] + ((p[1] - PACKED_KEY_COORD_MIN) << 3)
      for (let j = 0; j < i; j += 1) {
        const u = p[0] - (digits[j] & 7)
        const v = p[1] - ((digits[j] >>> 3) + PACKED_KEY_COORD_MIN)
        spans[i * 8 + j] = spans[j * 8 + i] = distanceBin(u * u + u * v + v * v)
      }
    }
    const tenuki = readBitplaneValue(view, HEADER_SIZE, data.pattern_count, entryIndex, 10)
    const delta = readBitplaneValue(view, data.centerOffset, data.pattern_count, entryIndex, 5)
    const center = ((tenuki >>> 5) + delta) & 31
    const cells = []
    let state = 0
    const selector = data.selectors[entryIndex]
    const types = RANKS[plusCount]
    const exact = (data.exactRows[entryIndex >>> 3] & (1 << (entryIndex & 7))) !== 0
    let bit = data.rowOffsets[entryIndex]
    for (let i = 0; i < pairTable.length; i += 1) {
      let ranks = 0
      const base = i * KEY_BASE
      for (let j = 0; j < stoneCount; j += 1) {
        ranks |= distances[base + digits[j]] << j
      }
      if (selector < 0) {
        if (!(view.getUint8(-selector + (i >>> 3)) & (1 << (i & 7)))) continue
        if (ranks < 0) ranks = 0
      } else if (ranks < 0 || !(ranks & selector)) {
        continue
      }
      const first = types[Math.clz32(ranks & -ranks)]
      ranks &= ranks - 1
      const second = types[Math.clz32(ranks & -ranks)]
      ranks &= ranks - 1
      const context = (exact ? CONTEXTS : 0) + (first & 15) * BINS + ((second & 15) >>> 1)
      const word = view.getUint32(valuesOffset + (bit >>> 3)) << (bit & 7)
      const code = table[(context << PREFIX_BITS) + (word >>> (32 - PREFIX_BITS))]
      const length = code & 15
      const symbol = code >>> 4
      bit += length
      let score = SPECIAL + symbol - LEVELS
      if (symbol < LEVELS) {
        const third = types[Math.clz32(ranks & -ranks)]
        const a = first >>> 4
        const b = second >>> 4
        const c = third >>> 4
        const triple = ((first & 15) * TYPES + (second & 15)) * TYPES + (third & 15)
        const gaps = (spans[a * 8 + b] * BINS + spans[a * 8 + c]) * BINS + spans[b * 8 + c]
        const multiplier = 128 + bias[blocks[triple] + gaps]
        const prediction = Math.min(SPECIAL - 1, (center * multiplier + 2) >>> 2)
        if (exact) {
          const residual = (symbol << 4) | ((word >>> (28 - length)) & 15)
          score = (residual + prediction + 512) & 1023
          bit += 4
        } else {
          // The cell ordinal counts all stored cells, including proof markers.
          const grid = metricGrid((entryIndex << 16) | cells.length, 28 * state)
          const level = (symbol + grid.nearest[prediction]) % LEVELS
          score = grid.levels[level]
          state = (level + 3 * state) & 15
        }
      }
      const pair = pairTable[i]
      cells.push([pair[0], pair[1], score])
    }
    const entry = { p: minusCount <= plusCount ? "red" : "blue", c: cells }
    if (tenuki !== PACKED_OPTIONAL_NULL) { entry.t = tenuki }
    data.lastIndex = entryIndex
    data.lastEntry = entry
    return entry
  }

  return {
    PACKED_DEAD_CELL,
    PACKED_CAPTURED_CELL,
    pointKey,
    pointsEqual,
    comparePoints,
    sortPoints,
    oppositeColor,
    parsePattern,
    parseHashPattern,
    moveCountForStoneCounts,
    applyTransformAx,
    inverseTransformId,
    formatPattern,
    formatHashPattern,
    canonicalizeLabeledPattern,
    shiftPoints,
    labeledFamilyDiff,
    inferBoardFromLabeledPattern,
    normalizeLoadedData,
    patternForIndex,
    patternEntryForLookupInData,
    randomPatternForBucket,
  }
})()
