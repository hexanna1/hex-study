window.HexOpeningCodec = (() => {
  const {
    bitmapRankBefore,
    bitmapRankCheckpoints,
    decodeOptionalThousandths,
    createMetricGrid,
    readAsciiMagic,
    readUvarintAt,
  } = window.HexStudyUI

  const { cellIdToMove } = globalThis.HexPosition

  const BUNDLE_MAGIC = "HOD"
  const HEADER_SIZE = 25
  const NODE_COUNT_MASK = 63
  const NODE_IS_CORE = 64
  const metricGrid = createMetricGrid(160, 80)
  const EXACT_PRIORS = 1
  const EXACT_SCORE = 2
  const PROTECTED = EXACT_PRIORS | EXACT_SCORE
  const OPTIONAL_NULL = 1023
  const ALTERNATIVE_RANKS = 5
  const MOVE_MODEL_BITS = 10
  const MOVE_MODEL_TOTAL = 1 << MOVE_MODEL_BITS
  const MOVE_MODEL_MASK = MOVE_MODEL_TOTAL - 1
  const MOVE_STATE_FLOOR = 1 << 23
  const NODE_INTERVAL = 32
  const RANK_INTERVAL = 64
  const LARGE_COUNT = 255
  const CORE = 0
  const LEAVES = 1
  const LINE_CACHE_CAPACITY = 128

  function readMetric(bytes, highOffset, index) {
    const low = (bytes[index >>> 2] >>> ((index & 3) * 2)) & 3
    return (bytes[highOffset + index] << 2) | low
  }

  function metricStream(wire, offset, groups) {
    const view = new DataView(wire.buffer)
    function cursors() {
      const starts = new Uint32Array(groups + 1)
      for (let i = 0; i < groups; i += 1) {
        starts[i + 1] = starts[i] + view.getUint32(offset, true)
        offset += 4
      }
      return starts
    }
    const full = cursors()
    const compact = cursors()
    const highOffset = Math.ceil(full[groups] / 4)
    const bytes = wire.subarray(offset, offset + highOffset + full[groups])
    const deltas = wire.subarray(offset + bytes.length, offset + bytes.length + compact[groups])
    return {
      end: offset + bytes.length + deltas.length,
      read(exact, index, group, prediction, sign) {
        if (exact) {
          return (prediction + sign * readMetric(bytes, highOffset, full[group]++)) & 1023
        }
        const grid = metricGrid(index)
        const delta = deltas[compact[group]++]
        return grid.levels[(grid.nearest[prediction] + sign * delta) & 255]
      },
    }
  }

  function decodeNodeFlags(bytes, nodeCount, offset, flagCount) {
    const nodes = new Int32Array(nodeCount)
    let index = -1
    for (let i = 0; i < flagCount; i += 1) {
      const flags = readUvarintAt(bytes, offset)
      offset = flags.offset
      index += flags.value + 1
      nodes[index] = NODE_IS_CORE
    }
    return { nodes, offset }
  }

  function isRedirect(bitmap, edge) {
    return (bitmap[edge >>> 3] & (1 << (edge & 7))) !== 0
  }

  function decodeRedirects(bytes, offset, edgeCount, redirectCount) {
    const bitmap = new Uint8Array(Math.ceil(edgeCount / 8))
    const targets = new Uint32Array(redirectCount)
    let position = -1
    for (let rank = 0; rank < redirectCount; rank += 1) {
      const gap = readUvarintAt(bytes, offset)
      offset = gap.offset
      position += gap.value + 1
      bitmap[position >>> 3] |= 1 << (position & 7)
      targets[rank] = position - rank
    }
    for (let rank = 0; rank < redirectCount; rank += 1) {
      const distance = readUvarintAt(bytes, offset)
      offset = distance.offset
      targets[rank] -= distance.value
    }
    return { bitmap, targets, visitOffset: offset, checkpoints: bitmapRankCheckpoints(bitmap, edgeCount, RANK_INTERVAL) }
  }

  function moveCount(data, index) {
    const count = data.nodes[index] & NODE_COUNT_MASK
    return count === NODE_COUNT_MASK ? data.wideCounts.get(index) : count
  }

  function decodeEdges(
    wire, presentOffset, frequencyCount, size, graph, candidateCount, redirects, precision,
    scoreStream, priorStream,
  ) {
    const { nodes } = graph
    const cellCount = size * size
    const alphabet = cellCount + ALTERNATIVE_RANKS
    const wide = alphabet > MOVE_MODEL_TOTAL
    const symbols = wide ? Math.ceil(alphabet / 2) : alphabet
    const lowOffset = presentOffset
    if (wide) presentOffset += Math.ceil((nodes.length - 1) / 8)
    const tableSize = (cellCount + 1) * symbols
    const slots = new Uint32Array((cellCount + 1) * MOVE_MODEL_TOTAL)
    let frequencyOffset = presentOffset + Math.ceil(tableSize / 8)
    let inputOffset = frequencyOffset + frequencyCount
    let modelIndex = 0
    for (let context = 0; context <= cellCount; context += 1) {
      const firstSlot = context * MOVE_MODEL_TOTAL
      let start = 0
      for (let move = 0; move < symbols; move += 1, modelIndex += 1) {
        if ((wire[presentOffset + (modelIndex >>> 3)] & (1 << (modelIndex & 7))) === 0) continue
        let minusOne = wire[frequencyOffset++]
        if (minusOne === 255) {
          minusOne = wire[inputOffset] | (wire[inputOffset + 1] << 8)
          inputOffset += 2
        }
        const frequency = minusOne + 1
        const code = (move << (2 * MOVE_MODEL_BITS)) | (start << MOVE_MODEL_BITS) | minusOne
        slots.fill(code, firstSlot + start, firstSlot + start + frequency)
        start += frequency
      }
    }

    // Literal moves use mover orientation. Predicted moves are in board coordinates.
    let toBoard = new Uint16Array(cellCount)
    let toNextPlayer = new Uint16Array(cellCount)
    for (let move = 0; move < cellCount; move += 1) {
      toBoard[move] = move
      toNextPlayer[move] = (move % size) * size + Math.floor(move / size)
    }
    const MoveIds = cellCount <= 256 ? Uint8Array : Uint16Array
    const moves = new MoveIds(candidateCount)
    const occupied = new Uint16Array(nodes.length)
    const alternatives = new Uint32Array(nodes.length)
    const predictions = new Uint32Array(nodes.length)
    let redirect = 0
    const incomingMoves = cellCount < 256 ? new Uint8Array(nodes.length) : new Uint16Array(nodes.length)
    incomingMoves[0] = cellCount
    let state = (wire[inputOffset] | wire[inputOffset + 1] << 8 | wire[inputOffset + 2] << 16 | wire[inputOffset + 3] << 24) >>> 0
    inputOffset += 4
    let nextPly = 1
    let nextChild = 1
    let candidateIndex = 0
    const scores = new Uint16Array(nodes.length)
    scores[0] = 500
    const priors = new Uint16Array(candidateCount)
    let redToPlay = true
    for (let index = 0; index < nodes.length; index += 1) {
      if (index === nextPly) {
        nextPly = nextChild
        redToPlay = !redToPlay
        const swap = toBoard
        toBoard = toNextPlayer
        toNextPlayer = swap
      }
      const count = moveCount(graph, index)
      if (!count) continue
      const parent = scores[index]
      const group = ((redToPlay ? parent : 1000 - parent) >>> 7) * 2
      const firstSlot = incomingMoves[index] * MOVE_MODEL_TOTAL
      const firstMove = candidateIndex
      let previous = 0
      let remaining = 1000
      // One nibble per unplayed alternative from two plies ago.
      const prediction = predictions[index]
      let pool = 0x76543210
      for (let candidate = 0; candidate < count; candidate += 1) {
        const shared = isRedirect(redirects.bitmap, candidateIndex)
        let move
        if (shared) {
          const target = redirects.targets[redirect++]
          move = occupied[index] ^ occupied[target]
        } else {
          const slot = state & MOVE_MODEL_MASK
          const code = slots[firstSlot + slot]
          const frequency = (code & MOVE_MODEL_MASK) + 1
          const start = (code >>> MOVE_MODEL_BITS) & MOVE_MODEL_MASK
          state = (state >>> MOVE_MODEL_BITS) * frequency + slot - start
          if (state < MOVE_STATE_FLOOR) {
            state = (state << 8) | wire[inputOffset++]
            if (state < MOVE_STATE_FLOOR) state = (state << 8) | wire[inputOffset++]
          }
          let symbol = code >>> (2 * MOVE_MODEL_BITS)
          if (wide) {
            const bit = nextChild - 1
            symbol = (symbol << 1) | ((wire[lowOffset + (bit >>> 3)] >>> (bit & 7)) & 1)
          }
          if (symbol < cellCount) move = toBoard[symbol]
          else {
            const shift = (symbol - cellCount) * 4
            const rank = (pool >>> shift) & 15
            const skip = rank >= (prediction & 15) ? 1 : 0
            move = moves[(prediction >>> 4) + rank + skip]
            const lower = (1 << shift) - 1
            pool = (pool & lower) | ((pool >>> 4) & ~lower)
          }
        }
        const priorGroup = count === 1 ? 0 : Math.min(3, candidate + 1)
        const midpoint = Math.max(0, Math.min(previous, remaining)) >> 1
        previous = priorStream.read(precision[index] & EXACT_PRIORS, candidateIndex, priorGroup, midpoint, 1)
        // Prediction must use the transmitted order even when rounding inverts priors.
        let dest = candidateIndex
        if (!(precision[index] & EXACT_PRIORS)) {
          while (dest > firstMove && priors[dest - 1] < previous) {
            priors[dest] = priors[dest - 1]
            dest -= 1
          }
        }
        priors[dest] = previous
        remaining -= previous
        moves[candidateIndex++] = move
        if (!shared) {
          scores[nextChild] = scoreStream.read(
            precision[nextChild] & EXACT_SCORE, nextChild, group + (candidate > 0), parent, redToPlay ? 1 : -1,
          )
          incomingMoves[nextChild] = toNextPlayer[move]
          occupied[nextChild] = occupied[index] ^ move
          alternatives[nextChild] = (firstMove << 4) | Math.min(candidate, 8)
          predictions[nextChild] = alternatives[index]
          nextChild += 1
        }
      }
    }
    return { moves, scores, priors }
  }

  // Random sampling counts lines, including different paths to a shared position.
  function readCount(data, nodeIndex, field) {
    const word = data.nodes[nodeIndex]
    if (((word >>> 8) & 255) !== LARGE_COUNT) { return (word >>> (8 + 8 * field)) & 255 }
    return data.large[nodeIndex >>> 16][2 * (word >>> 16) + field]
  }

  function indexGraph(
    wire, overflowEnd, nodes, candidateCount, redirects, precision, cutoff,
  ) {
    const nodeCount = nodes.length
    const checkpointCount = Math.ceil(nodeCount / NODE_INTERVAL)
    const candidateCheckpoints = new Uint32Array(checkpointCount)
    const large = Array.from({ length: Math.ceil(nodeCount / 65536) }, () => [])
    const visits = new Uint32Array(nodeCount)
    let visitOffset = redirects.visitOffset
    const graph = { nodes, visits, large, wideCounts: new Map() }
    let candidateStart = candidateCount
    let redirectIndex = redirects.targets.length
    let nextTreeChild = nodeCount - 1

    // Reverse BFS makes all child counts available before their parents.
    for (let nodeIndex = nodeCount - 1; nodeIndex >= 0; nodeIndex -= 1) {
      let count = (wire[HEADER_SIZE + (nodeIndex >>> 2)] >>> ((nodeIndex & 3) * 2)) & 3
      if (count === 3) {
        count = wire[--overflowEnd]
        if (count & 128) count = (count & 127) | (wire[--overflowEnd] << 7)
      }
      if (count >= NODE_COUNT_MASK) graph.wideCounts.set(nodeIndex, count)
      const word = nodes[nodeIndex] | Math.min(count, NODE_COUNT_MASK)
      candidateStart -= count
      let core = nodeIndex > 0 && (word & NODE_IS_CORE) ? 1 : 0
      let leaves = count ? 0 : 1
      const delta = readUvarintAt(wire, visitOffset)
      visitOffset = delta.offset
      const childEnd = nextTreeChild
      const redirectEnd = redirectIndex
      let total = 1 + ((delta.value >>> 1) ^ -(delta.value & 1))
      for (let edge = candidateStart + count - 1; edge >= candidateStart; edge -= 1) {
        const shared = isRedirect(redirects.bitmap, edge)
        const target = shared ? redirects.targets[--redirectIndex] : nextTreeChild--
        if (!shared) total += visits[target]
        if (target <= nodeIndex || target >= nodeCount) { throw new Error("Opening redirect topology is invalid") }
        core += readCount(graph, target, CORE)
        leaves += readCount(graph, target, LEAVES)
      }
      visits[nodeIndex] = total
      if (total > cutoff || precision[nodeIndex] === PROTECTED) {
        precision[nodeIndex] = PROTECTED
        for (let j = nextTreeChild + 1; j <= childEnd; j++) precision[j] |= EXACT_SCORE
        for (let j = redirectIndex; j < redirectEnd; j++) precision[redirects.targets[j]] |= EXACT_SCORE
      }
      if (core < LARGE_COUNT && leaves <= 255) {
        nodes[nodeIndex] = word | (core << 8) | (leaves << 16)
      } else {
        const page = large[nodeIndex >>> 16]
        nodes[nodeIndex] = word | (LARGE_COUNT << 8) | ((page.length / 2) << 16)
        page.push(core, leaves)
      }
      if (nodeIndex % NODE_INTERVAL === 0) {
        const block = nodeIndex / NODE_INTERVAL
        candidateCheckpoints[block] = candidateStart
      }
    }
    if (nodeCount === 0 || nextTreeChild !== 0 || candidateStart || redirectIndex) {
      throw new Error("Opening node topology is incomplete")
    }
    return { candidateCheckpoints, ...graph }
  }

  function normalizeLoadedData(rawBuffer) {
    if (!(rawBuffer instanceof ArrayBuffer) || rawBuffer.byteLength < HEADER_SIZE) {
      throw new Error("Unsupported opening data format")
    }
    const view = new DataView(rawBuffer)
    if (readAsciiMagic(view, 0, 3) !== BUNDLE_MAGIC) { throw new Error("Unsupported opening data format") }
    const boardSize = view.getUint16(3, true)
    const nodeCount = view.getUint32(5, true)
    const candidateCount = view.getUint32(9, true)
    const redirectCount = view.getUint32(13, true)
    const largeCount = view.getUint32(17, true)
    const flagCount = view.getUint32(21, true)
    if (boardSize === 0) { throw new Error("Unsupported opening board size") }
    const wire = new Uint8Array(rawBuffer)
    const overflowEnd = HEADER_SIZE + Math.ceil(nodeCount / 4) + largeCount
    const { nodes, offset: moveOffset } = decodeNodeFlags(wire, nodeCount, overflowEnd, flagCount)
    const header = moveOffset + 4 + view.getUint32(moveOffset, true)
    const cutoff = view.getUint32(header, true)
    const precisionEnd = header + 8 + view.getUint32(header + 4, true)
    const precision = new Uint8Array(nodeCount)
    for (let pos = header + 8; pos < precisionEnd;) {
      const tag = readUvarintAt(wire, pos)
      precision[tag.value >>> 1] = tag.value & 1 ? EXACT_PRIORS : PROTECTED
      pos = tag.offset
    }
    const scoreStream = metricStream(wire, precisionEnd, 16)
    const priorStream = metricStream(wire, scoreStream.end, 4)
    const redirects = decodeRedirects(wire, priorStream.end, candidateCount, redirectCount)
    const indexes = indexGraph(wire, overflowEnd, nodes, candidateCount, redirects, precision, cutoff)
    const frequencyCount = view.getUint32(moveOffset + 4, true)
    const edges = decodeEdges(
      wire, moveOffset + 8, frequencyCount, boardSize, indexes, candidateCount, redirects, precision,
      scoreStream, priorStream,
    )
    return {
      board_size: boardSize, nodeCount,
      redirects, ...edges, ...indexes,
      moveNames: Array.from({ length: boardSize * boardSize }, (_, index) => cellIdToMove(index, boardSize)),
      nodeByLine: new Map(), descendantCounts: new Map(),
    }
  }

  function candidateStartAt(data, nodeIndex) {
    const block = Math.floor(nodeIndex / NODE_INTERVAL)
    let candidate = data.candidateCheckpoints[block]
    for (let index = block * NODE_INTERVAL; index < nodeIndex; index += 1) {
      const count = moveCount(data, index)
      candidate += count
    }
    return candidate
  }

  function openingChildIndices(data, nodeIndex, edgeStart = candidateStartAt(data, nodeIndex)) {
    const count = moveCount(data, nodeIndex)
    const { bitmap, checkpoints, targets } = data.redirects
    let redirectIndex = bitmapRankBefore(bitmap, checkpoints, edgeStart, RANK_INTERVAL)
    let nextTreeChild = 1 + edgeStart - redirectIndex
    const children = new Array(count)
    for (let index = 0; index < count; index += 1) {
      children[index] = isRedirect(bitmap, edgeStart + index) ? targets[redirectIndex++] : nextTreeChild++
    }
    return children
  }

  function openingDescendantCount(data, nodeIndex) {
    if (!data || !Number.isInteger(nodeIndex) || nodeIndex < 0 || nodeIndex >= data.nodeCount) { return 0 }
    if (nodeIndex === 0) return data.nodeCount - 1
    if (!moveCount(data, nodeIndex)) return 0
    const cached = data.descendantCounts.get(nodeIndex)
    if (cached !== undefined) return cached
    const seen = new Set([nodeIndex])
    for (const index of seen) {
      if (!moveCount(data, index)) continue
      for (const child of openingChildIndices(data, index)) seen.add(child)
    }
    const count = seen.size - 1
    data.descendantCounts.set(nodeIndex, count)
    return count
  }

  function openingMove(data, candidateIndex) { return data.moveNames[data.moves[candidateIndex]] }

  function makeCandidate(move, line, childIndex, prior, redMetric, ply) {
    const moverMetric = (ply & 1) ? 1000 - redMetric : redMetric
    return {
      move, childLine: line + move, childIndex,
      prior: decodeOptionalThousandths(prior, OPTIONAL_NULL),
      tree_mover_winrate: moverMetric / 1000,
    }
  }

  function decodeOpeningNode(data, nodeIndex, line, ply) {
    const cached = data.nodeByLine.get(line)
    if (cached) { return cached }
    const count = moveCount(data, nodeIndex)
    const candidates = new Array(count)
    if (count) {
      const candidate = candidateStartAt(data, nodeIndex)
      const children = openingChildIndices(data, nodeIndex, candidate)
      for (let index = 0; index < count; index += 1) {
        const prior = data.priors[candidate + index]
        const child = children[index]
        candidates[index] = makeCandidate(openingMove(data, candidate + index), line, child, prior, data.scores[child], ply)
      }
    }
    const node = { index: nodeIndex, candidates }
    if (data.nodeByLine.size >= LINE_CACHE_CAPACITY) {
      data.nodeByLine.delete(data.nodeByLine.keys().next().value)
    }
    data.nodeByLine.set(line, node)
    return node
  }

  function openingRandomLineCount(data, kind) {
    return readCount(data, 0, kind === "core" ? CORE : LEAVES)
  }

  function openingLineForRandomRank(data, kind, rank) {
    const core = kind === "core"
    const field = core ? CORE : LEAVES
    let nodeIndex = 0
    let line = ""
    const { bitmap, checkpoints, targets } = data.redirects
    while (true) {
      const word = data.nodes[nodeIndex]
      if (core && nodeIndex > 0 && (word & NODE_IS_CORE)) {
        if (rank === 0) { return line }
        rank -= 1
      }
      const count = moveCount(data, nodeIndex)
      if (!count) return line
      const candidate = candidateStartAt(data, nodeIndex)
      let redirectIndex = bitmapRankBefore(bitmap, checkpoints, candidate, RANK_INTERVAL)
      let nextTreeChild = 1 + candidate - redirectIndex
      let selected = false
      for (let index = 0; index < count; index += 1) {
        const child = isRedirect(bitmap, candidate + index) ? targets[redirectIndex++] : nextTreeChild++
        const weight = readCount(data, child, field)
        if (rank < weight) {
          nodeIndex = child
          line += openingMove(data, candidate + index)
          selected = true
          break
        }
        rank -= weight
      }
      if (!selected) { throw new Error("Unsupported opening random index") }
    }
  }

  return {
    normalizeLoadedData,
    openingDescendantCount,
    decodeOpeningNode,
    openingRandomLineCount,
    openingLineForRandomRank,
  }
})()
