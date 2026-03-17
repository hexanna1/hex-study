const BOARD_RADIUS = 6
const HEX_SIZE = 24
const VIEW_PADDING = 38
const CENTER_POINT = [0, 0]
const TENUKI_POINT = [-BOARD_RADIUS - 2, Math.round((2 * BOARD_RADIUS) / 3)]

const {
  copyButtonText,
  createBoardPointerController,
  createModeButtonGroup,
  installBoardShortcuts,
  installPositionClipboard,
  pastedPosition,
  installEditShortcuts,
  installSelectorTaps,
  createSvgTools,
  decodeThousandths,
  decodeLocationHash,
  closeHashBlock,
  fetchStudyBundle,
  formatVisits,
  metricHeatFill,
  percentText,
  replaceHash,
  rgbText,
  setCopyButtonValue,
  setTurnStatus,
  setSvgViewBoxFromPixels,
  THEME,
} = window.HexStudyUI
const { BLUE_RGB, GRID_EDGE, OFF_WHITE_RGB, RED_RGB } = THEME

const {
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
  patternEntryForLookupInData,
  randomPatternForBucket,
} = window.HexPatternCodec

const elements = {
  board: document.getElementById("board"),
  clearBtn: document.getElementById("clear-btn"),
  randomBtn: document.getElementById("random-btn"),
  randomLe4Btn: document.getElementById("random-le4-btn"),
  random5Btn: document.getElementById("random-5-btn"),
  random6Btn: document.getElementById("random-6-btn"),
  symmetryButtons: Array.from(document.querySelectorAll(".symmetry-btn")),
  turnIndicator: document.getElementById("turn-indicator"),
  patternInput: document.getElementById("pattern-input"),
  canonicalPattern: document.getElementById("canonical-pattern"),
  patternsCount: document.getElementById("patterns-count"),
  lookupStatus: document.getElementById("lookup-status"),
}

const { appendHex, appendText, beginFrame, endFrame, pointToPixel: rawPointToPixel, setHoverTurn } = createSvgTools({
  board: elements.board,
  hexSize: HEX_SIZE,
  defaultFill: rgbText(OFF_WHITE_RGB),
  defaultStroke: GRID_EDGE,
  defaultStrokeWidth: "1",
})

const state = {
  dataByLayerId: new Map(),
  loadingPromiseByLayerId: new Map(),
  errorByLayerId: new Map(),
  activeLayerId: null,
  inputError: null,
  board: null,
  overlay: new Map(),
  tenukiEntry: null,
  canonical: null,
  drag: null,
  showCoords: false,
  randomBucket: "le4",
}
let boardPointerController = null
let randomRequestId = 0

const randomBucketControls = createModeButtonGroup({
  state,
  field: "randomBucket",
  rows: [["le4", elements.randomLe4Btn], ["5", elements.random5Btn], ["6", elements.random6Btn]],
  render: () => syncRandomModeUi(),
})

function hexRadius(q, r) { return Math.max(Math.abs(q), Math.abs(r), Math.abs(q + r)) }

function centeredPatternBoard({ plus, minus }) {
  const inferred = inferBoardFromLabeledPattern(plus, minus)
  const { red, blue, toPlay, tenukiOwner } = inferred
  if (!red.length) { throw new Error("Pattern must contain at least one red stone") }

  const stones = [...red, ...blue]
  function fitsAround([q, r]) {
    return stones.every(([x, y]) => hexRadius(x - q, y - r) <= BOARD_RADIUS)
  }
  if (red.some(pointAtCenter) && fitsAround(CENTER_POINT)) { return inferred }
  const anchor = red.find(fitsAround)
  // Side-relative notation can also describe a red tenuki. Keep the fixed
  // center stone when the usual interpretation would hide part of the pattern.
  if (!anchor && !tenukiOwner && blue.some(pointAtCenter) && fitsAround(CENTER_POINT)) {
    return { red: blue, blue: red, toPlay: oppositeColor(toPlay), tenukiOwner: "red" }
  }
  const [q, r] = anchor ?? red[0]
  return { ...inferred, red: shiftPoints(red, -q, -r), blue: shiftPoints(blue, -q, -r) }
}

function pointAtCenter(point) { return comparePoints(point, CENTER_POINT) === 0 }

function pointAtTenuki(point) { return comparePoints(point, TENUKI_POINT) === 0 }

function createBoardState({ red, blue, toPlay, tenukiOwner = null }) {
  const occupied = new Map()
  for (const [q, r] of red) { occupied.set(pointKey(q, r), "red") }
  for (const [q, r] of blue) { occupied.set(pointKey(q, r), "blue") }
  return { red: sortPoints(red), blue: sortPoints(blue), toPlay, tenukiOwner, occupied }
}

function boardPatternState() {
  const { red, blue, toPlay } = state.board
  const plus = toPlay === "red" ? red : blue
  const minus = toPlay === "red" ? blue : red
  return { plus, minus, toPlay, rawPattern: formatPattern(plus, minus) }
}

function lookupToPlayForBoardState(boardState) {
  const diff = labeledFamilyDiff(boardState.plus.length, boardState.minus.length)
  return diff !== null ? (diff <= 0 ? "red" : "blue") : boardState.toPlay
}

function lastMoveColorForBoardState(boardState) { return oppositeColor(boardState.toPlay) }

function canToggleTenuki(boardState) {
  const diff = boardState.red.length - boardState.blue.length
  if (boardState.tenukiOwner !== null) { return boardState.tenukiOwner === lastMoveColorForBoardState(boardState) }
  return (diff === 0 && boardState.toPlay === "red") || (diff === 1 && boardState.toPlay === "blue")
}

function toggleTenukiState(boardState) {
  if (!canToggleTenuki(boardState)) { return null }
  return {
    ...boardState,
    toPlay: oppositeColor(boardState.toPlay),
    tenukiOwner: boardState.tenukiOwner === null ? boardState.toPlay : null,
  }
}

function setCandidateOverlay(entry, canonical) {
  const inverseId = inverseTransformId(canonical.transformId)
  for (const [q, r, score] of entry.c) {
    const point = applyTransformAx([q + canonical.anchor[0], r + canonical.anchor[1]], inverseId)
    const fraction = score === PACKED_DEAD_CELL || score === PACKED_CAPTURED_CELL ? 0 : decodeThousandths(score)
    state.overlay.set(pointKey(...point), { fill: metricHeatFill(fraction), text: percentText(fraction) })
  }
  state.tenukiEntry = decodeThousandths(entry.t)
}

function patternLayerIdForMoveCount(moveCount) {
  if (moveCount === 6) return "m6"
  return moveCount >= 1 && moveCount <= 5 ? "base" : null
}

function patternLayerLoadFailed(layerId) { return state.errorByLayerId.has(layerId) }

function patternLayerLoadingLabel(layerId) {
  return layerId === "m6" ? "Loading 6-move patterns..." : "Loading patterns…"
}

function syncHashFromBoard(boardState) {
  const nextHash =
    boardState.rawPattern === "+[]-[0,0]" ? "" : `#${formatHashPattern(boardState.plus, boardState.minus)}`
  replaceHash(nextHash)
}

function currentPatternText(boardState = boardPatternState()) {
  return positions[cursor].input ?? boardState.rawPattern
}

function syncFromBoard({ rewriteInput = false, loadData = true } = {}) {
  const boardState = boardPatternState()
  state.overlay.clear()
  state.tenukiEntry = null

  if (rewriteInput) {
    elements.patternInput.value = currentPatternText(boardState)
    state.inputError = null
  }

  const canonical = canonicalizeLabeledPattern(boardState.plus, boardState.minus)
  const lookupToPlay = lookupToPlayForBoardState(boardState)
  state.canonical = canonical.pattern
  setCopyButtonValue(elements.canonicalPattern, canonical.pattern)
  setTurnStatus(elements.turnIndicator, boardState.toPlay)
  if (!state.inputError) { syncHashFromBoard(boardState) }

  if (state.inputError) {
    elements.lookupStatus.textContent = state.inputError
    renderBoard()
    return
  }

  const moveCount = moveCountForStoneCounts(canonical.plus.length, canonical.minus.length)
  const layerId = patternLayerIdForMoveCount(moveCount)
  state.activeLayerId = layerId
  const data = state.dataByLayerId.get(layerId)
  if (loadData) { preloadPatternLayers() }
  const entry = patternEntryForLookupInData(data, canonical)
  if (entry) {
    if (entry.p === lookupToPlay) {
      setCandidateOverlay(entry, canonical)
      elements.lookupStatus.textContent = "Matched precomputed pattern."
    } else { elements.lookupStatus.textContent = "Found the pattern, but the side to play did not match." }
  } else if (patternLayerLoadFailed(layerId)) {
    elements.lookupStatus.textContent = "Pattern bundle failed to load."
  } else if (layerId && !data) {
    elements.lookupStatus.textContent = patternLayerLoadingLabel(layerId)
  } else { elements.lookupStatus.textContent = "No precomputed pattern data for this pattern." }

  renderBoard()
}

function pointToPixel(point) {
  const [q, r] = point
  return rawPointToPixel(q, r)
}

function hexBallPoints(radius) {
  const out = []
  for (let q = -radius; q <= radius; q += 1) {
    for (let r = -radius; r <= radius; r += 1) {
      if (hexRadius(q, r) <= radius) { out.push([q, r]) }
    }
  }
  return out
}

const FIXED_BOARD_POINTS = hexBallPoints(BOARD_RADIUS)

function setupViewBox() {
  const points = [...FIXED_BOARD_POINTS, TENUKI_POINT]
  const pixels = points.map((point) => pointToPixel(point))
  setSvgViewBoxFromPixels(elements.board, pixels, VIEW_PADDING)
}

function pointFromHexElement(element) {
  if (!(element instanceof Element)) { return null }
  const hex = element.closest("[data-board-point='1']")
  if (!(hex instanceof Element)) { return null }
  const qText = hex.getAttribute("data-q")
  const rText = hex.getAttribute("data-r")
  if (qText === null || rText === null) { return null }
  return [Number(qText), Number(rText)]
}

function pointFromClientPosition(clientX, clientY) {
  return pointFromHexElement(document.elementFromPoint(clientX, clientY))
}

function patternDragData(point) {
  if (pointAtCenter(point) || pointAtTenuki(point)) { return null }
  const sourceColor = state.board.occupied.get(pointKey(...point))
  return sourceColor ? { sourceColor } : null
}

function dragTargetFromPoint(sourcePoint, point) {
  if (point === null) { return null }
  if (pointAtCenter(point) || pointAtTenuki(point) || pointsEqual(point, sourcePoint)) { return null }
  if (state.board.occupied.has(pointKey(...point))) { return null }
  return [point[0], point[1]]
}

function beginPatternDrag(interaction) {
  state.drag = {
    pointerId: interaction.pointerId,
    startPoint: interaction.startPoint,
    sourceColor: interaction.dragData.sourceColor,
    targetPoint: null,
  }
  renderBoard()
}

function movePatternDrag(_interaction, point) {
  if (!state.drag) { return }
  const nextTarget = dragTargetFromPoint(state.drag.startPoint, point)
  const targetUnchanged =
    (state.drag.targetPoint === null && nextTarget === null) ||
    (state.drag.targetPoint !== null && nextTarget !== null && pointsEqual(state.drag.targetPoint, nextTarget))
  if (targetUnchanged) { return }
  state.drag.targetPoint = nextTarget
  renderBoard()
}

const positions = []
const undo = []
const redo = []
let cursor = 0
const navigation = {
  newGame: clearBoard,
  toggleTenuki: () => activateBoardPoint(TENUKI_POINT),
  canDelete: () => positions.length > 1,
  deleteFromCursor() {
    const end = Math.min(cursor, positions.length - 2)
    editPositions(end + 1, [], end)
  },
  goFirst: () => selectPosition(0),
  goPrevious: () => selectPosition(cursor - 1),
  goNext: () => selectPosition(cursor + 1),
  goLast: () => selectPosition(positions.length - 1),
}
installEditShortcuts(() => restorePositions(undo, redo), () => restorePositions(redo, undo))

function selectPosition(index) {
  if (index === cursor || index < 0 || index >= positions.length) { return false }
  showPosition(index)
  return true
}

function showPosition(index) {
  cancelBoardInteractionForBoardChange()
  cursor = index
  state.board = positions[cursor].board
  syncFromBoard({ rewriteInput: true })
}

function replaceTail(start, tail, index, history) {
  const removed = positions.splice(start, positions.length - start, ...tail)
  history.push({ start, tail: removed, cursor })
  showPosition(index)
}

function editPositions(start, tail, index) {
  redo.length = 0
  replaceTail(start, tail, index, undo)
}

function restorePositions(source, destination) {
  if (!source.length) { return }
  const edit = source.pop()
  replaceTail(edit.start, edit.tail, edit.cursor, destination)
}

function commitBoardChange(board, placement = null) {
  editPositions(cursor + 1, [{ board: createBoardState(board), placement }], cursor + 1)
}

function activateBoardPoint(point) {
  if (point === null || pointAtCenter(point)) { return }
  // Only placements have a move to take back. Imports and drags are snapshots.
  const last = positions[cursor].placement
  if (last && pointsEqual(last, point)) {
    if (cursor < positions.length - 1) { navigation.goPrevious() }
    else { navigation.deleteFromCursor() }
    return
  }
  const next = positions[cursor + 1]?.placement
  if (next && pointsEqual(next, point)) {
    navigation.goNext()
    return
  }
  const boardState = state.board
  if (pointAtTenuki(point)) {
    const toggled = toggleTenukiState(boardState)
    if (toggled) { commitBoardChange(toggled, toggled.tenukiOwner ? point : null) }
    return
  }

  const stone = boardState.occupied.get(pointKey(...point))
  if (stone) {
    if (stone !== lastMoveColorForBoardState(boardState)) { return }
    const rest = boardState[stone].filter((other) => !pointsEqual(other, point))
    commitBoardChange({ ...boardState, [stone]: rest, toPlay: stone })
  } else {
    const color = boardState.toPlay
    commitBoardChange({ ...boardState, [color]: [...boardState[color], point], toPlay: oppositeColor(color) }, point)
  }
}

function renderBoard() {
  beginFrame({ cacheShapes: true })
  const dragActive = Boolean(state.drag)
  elements.board.classList.toggle("dragging", dragActive)

  const boardState = state.board
  const tenukiMarked = boardState.tenukiOwner !== null
  setHoverTurn(boardState.toPlay)
  const dragSourceKey = dragActive ? pointKey(state.drag.startPoint[0], state.drag.startPoint[1]) : null
  const dragTargetKey =
    dragActive && state.drag.targetPoint ? pointKey(state.drag.targetPoint[0], state.drag.targetPoint[1]) : null

  for (const point of FIXED_BOARD_POINTS) {
    const key = pointKey(point[0], point[1])
    const stone = boardState.occupied.get(key)
    const overlay = state.overlay.get(key)
    let fill = rgbText(OFF_WHITE_RGB)
    const classes = ["board-hex"]
    if (overlay) {
      fill = overlay.fill
      classes.push("candidate")
    }
    if (stone) { fill = stone === "red" ? rgbText(RED_RGB) : rgbText(BLUE_RGB) }
    if (dragSourceKey === key) { classes.push("drag-source") }
    const hitClasses = ["board-hover-hit"]
    if (!pointAtCenter(point)) { hitClasses.push("clickable") }
    if (stone && !pointAtCenter(point)) { hitClasses.push("board-drag-hit") }
    if (!stone && !pointAtCenter(point)) { hitClasses.push("hoverable") }
    appendHex(point, {
      fill: "transparent",
      stroke: "none",
      className: hitClasses.join(" "),
      boardPoint: true,
      size: HEX_SIZE,
    })
    const hex = appendHex(point, {
      fill,
      className: `${classes.join(" ")} board-hex-face`,
      stroke: overlay ? "none" : GRID_EDGE,
    })
    if (state.showCoords) {
      appendText(hex.cx, hex.cy, key, "cell-text", stone ? rgbText(OFF_WHITE_RGB) : null)
    } else if (overlay && !stone && dragTargetKey !== key) {
      appendText(hex.cx, hex.cy, overlay.text)
    }
  }

  appendHex(TENUKI_POINT, {
    fill: "transparent",
    stroke: "none",
    className: canToggleTenuki(boardState)
      ? tenukiMarked
        ? "board-hover-hit clickable"
        : "board-hover-hit clickable hoverable"
      : "board-hover-hit",
    boardPoint: true,
    size: HEX_SIZE,
  })

  const tenukiShaded = !tenukiMarked && state.tenukiEntry !== null
  const tenukiHex = appendHex(TENUKI_POINT, {
    fill: tenukiMarked
      ? rgbText(boardState.tenukiOwner === "red" ? RED_RGB : BLUE_RGB)
      : tenukiShaded
        ? metricHeatFill(state.tenukiEntry)
        : rgbText(OFF_WHITE_RGB),
    className:
      tenukiMarked || tenukiShaded ? "board-hex tenuki candidate board-hex-face" : "board-hex tenuki board-hex-face",
    stroke: tenukiShaded ? "none" : GRID_EDGE,
  })
  appendText(tenukiHex.cx, tenukiHex.cy - HEX_SIZE * 1.28, "Tenuki", "tenuki-label")
  if (state.tenukiEntry !== null) {
    appendText(
      tenukiHex.cx,
      tenukiHex.cy,
      percentText(state.tenukiEntry),
      "cell-text tenuki-text",
      tenukiMarked ? rgbText(OFF_WHITE_RGB) : null,
    )
  }

  if (dragActive && state.drag.targetPoint) {
    const ghostFill = state.drag.sourceColor === "red" ? rgbText(RED_RGB) : rgbText(BLUE_RGB)
    appendHex(state.drag.targetPoint, { fill: ghostFill, stroke: "none", className: "board-ghost" })
  }
  endFrame()
}

function cancelBoardInteractionForBoardChange() {
  randomRequestId += 1
  boardPointerController?.cancel({ notify: false })
  state.drag = null
}

function finishPatternDrag(interaction, releasePoint) {
  const targetPoint = dragTargetFromPoint(interaction.startPoint, releasePoint)
  state.drag = null
  if (targetPoint) {
    const { sourceColor } = interaction.dragData
    const stones = state.board[sourceColor].map((p) => pointsEqual(p, interaction.startPoint) ? targetPoint : p)
    commitBoardChange({ ...state.board, [sourceColor]: stones })
  } else { renderBoard() }
}

function cancelPatternPointerInteraction(interaction) {
  if (interaction.dragging) {
    state.drag = null
    renderBoard()
  }
}

boardPointerController = createBoardPointerController({
  board: elements.board,
  pointFromTarget: pointFromHexElement,
  pointFromClientPosition,
  pointsEqual,
  dragDataForPoint: patternDragData,
  onTap: activateBoardPoint,
  onDragStart: beginPatternDrag,
  onDragMove: movePatternDrag,
  onDrop: finishPatternDrag,
  onCancel: cancelPatternPointerInteraction,
})

function clearBoard() {
  applyParsedPattern({ plus: [], minus: [CENTER_POINT] }, { rewriteInput: true })
}

function applyParsedPattern(parsed, { rewriteInput = false } = {}) {
  const board = createBoardState(centeredPatternBoard(parsed))
  cancelBoardInteractionForBoardChange()
  state.board = board
  state.inputError = null
  if (rewriteInput) { elements.patternInput.value = formatPattern(parsed.plus, parsed.minus) }
  undo.length = 0
  redo.length = 0
  positions.length = 0
  // Imported coordinates can differ from the centered board coordinates.
  positions.push({ board: state.board, input: elements.patternInput.value })
  cursor = 0
  syncFromBoard()
}

function loadPatternFromInput() {
  try { applyParsedPattern(parsePattern(elements.patternInput.value)) } catch (error) {
    state.inputError = String(error instanceof Error ? error.message : error)
    elements.lookupStatus.textContent = state.inputError
  }
}

function syncBoardFromLocationHash() {
  const text = decodeLocationHash()?.trim()
  if (text) {
    try {
      const parsed = parseHashPattern(closeHashBlock(text, ")"))
      applyParsedPattern(parsed, { rewriteInput: true })
      return
    } catch {}
  }
  clearBoard()
}

async function loadRandomPattern(bucket = state.randomBucket) {
  const requestId = ++randomRequestId
  const input = elements.patternInput.value
  const layerId = bucket === "6" ? "m6" : "base"
  const data = await ensurePatternLayerLoaded(layerId)
  if (requestId !== randomRequestId || input !== elements.patternInput.value) return
  const pattern = randomPatternForBucket(data, bucket, state.canonical)
  if (!pattern) {
    elements.lookupStatus.textContent = patternLayerLoadFailed(layerId)
      ? "Pattern bundle failed to load."
      : "No patterns available for that random bucket."
    return
  }
  elements.patternInput.value = pattern
  loadPatternFromInput()
}

function syncRandomModeUi() { randomBucketControls.sync() }

async function ensurePatternLayerLoaded(layerId) {
  const existingData = state.dataByLayerId.get(layerId)
  if (existingData) return existingData
  const existingPromise = state.loadingPromiseByLayerId.get(layerId)
  if (existingPromise) { return existingPromise }
  const retrying = state.errorByLayerId.delete(layerId)
  if (retrying && layerId === state.activeLayerId && !state.inputError) {
    elements.lookupStatus.textContent = patternLayerLoadingLabel(layerId)
  }
  const promise = (async () => {
    const buffer = await fetchStudyBundle(`./data/pattern_index_${layerId}.bin.gz`)
    const data = normalizeLoadedData(buffer)
    state.dataByLayerId.set(layerId, data)
    const count = data.corpus_count
    const label = count ? `${formatVisits(count)} pattern${count === 1 ? "" : "s"} in corpus` : ""
    if (elements.patternsCount.textContent !== label) { elements.patternsCount.textContent = label }
    return data
  })()
    .catch((error) => {
      state.errorByLayerId.set(layerId, String(error instanceof Error ? error.message : error))
      return null
    })
    .finally(() => {
      state.loadingPromiseByLayerId.delete(layerId)
      if (layerId === state.activeLayerId) syncFromBoard({ loadData: false })
    })
  state.loadingPromiseByLayerId.set(layerId, promise)
  return promise
}

function preloadPatternLayers() {
  const first = state.activeLayerId || "base"
  void ensurePatternLayerLoaded(first)
  void ensurePatternLayerLoaded(first === "base" ? "m6" : "base")
}

async function copyCanonicalPattern() {
  const text = String(elements.canonicalPattern.textContent || "").trim()
  if (!text || text === "—") { return }
  await copyButtonText(elements.canonicalPattern, text)
}

elements.clearBtn.addEventListener("click", () => clearBoard())
elements.randomBtn.addEventListener("click", () => { void loadRandomPattern() })
elements.randomLe4Btn.addEventListener("click", () => { randomBucketControls.set("le4") })
elements.random5Btn.addEventListener("click", () => { randomBucketControls.set("5") })
elements.random6Btn.addEventListener("click", () => { randomBucketControls.set("6") })
elements.canonicalPattern.addEventListener("click", () => { void copyCanonicalPattern() })
elements.patternInput.addEventListener("input", () => { void loadPatternFromInput() })
elements.patternInput.addEventListener("keydown", (event) => {
  if (event.isComposing || event.defaultPrevented) { return }
  if (event.key === "Enter") {
    event.preventDefault()
    if (!state.inputError) { elements.patternInput.blur() }
  } else if (event.key === "Escape") {
    if (state.inputError) { syncFromBoard({ rewriteInput: true }) }
    elements.patternInput.blur()
  }
})
for (const button of elements.symmetryButtons) {
  button.addEventListener("click", () => {
    const pattern = String(button.getAttribute("data-pattern") || "").trim()
    if (!pattern) { return }
    elements.patternInput.value = pattern
    void loadPatternFromInput()
  })
}

installPositionClipboard({
  copy: currentPatternText,
  paste(text) {
    const pattern = pastedPosition(text, /(?:^|\/)patterns\.html(?:\?.*)?$/i)
    if (!pattern) { return false }
    try {
      const parsed = pattern.startsWith("(") ? parseHashPattern(closeHashBlock(pattern, ")")) : parsePattern(pattern)
      applyParsedPattern(parsed, { rewriteInput: true })
      return true
    } catch { return false }
  },
})
installBoardShortcuts(state, renderBoard, navigation)

installSelectorTaps()
setupViewBox()
syncRandomModeUi()
window.addEventListener("hashchange", syncBoardFromLocationHash)
window.addEventListener("online", preloadPatternLayers)
syncBoardFromLocationHash()
