const AVAILABLE_BOARD_SIZES = document.documentElement.dataset.openingBoardSizes.split(",").map(Number)
const DEFAULT_BOARD_SIZE = AVAILABLE_BOARD_SIZES[0]
const {
  copyButtonText,
  decodeLocationHash,
  replaceHash,
  createBoardSizeStep,
  createKeyedDataLoader,
  createLineNavigator,
  createModeButtonGroup,
  installSelectorTaps,
  fetchStudyBundle,
  formatVisits,
  formatSubtreeCount,
  handlePageButtonClick,
  installBoardShortcuts,
  installPositionClipboard,
  pastedHexPosition,
  installMoveNavigation,
  hexWorldUrlWithCursor,
  metricHeatFill,
  renderBoardLinks,
  rgbText,
  setButtonDisabled,
  setCopyButtonValue,
  setTurnStatus,
  syncPressedButtonGroup,
  THEME,
} = window.HexStudyUI
const {
  createBoardSvg,
  numberText,
  renderMoveTreeBoard,
} = window.HexMoveTree
const {
  compactMoveStream,
  parseCompactCursorHash,
  formatCell,
  formatLine,
  normalizeLine,
  parseCell,
  parseMoves,
} = globalThis.HexPosition
const { GRID_EDGE, OFF_WHITE_RGB } = THEME

const {
  normalizeLoadedData,
  openingDescendantCount,
  decodeOpeningNode,
  openingRandomLineCount,
  openingLineForRandomRank,
} = window.HexOpeningCodec

const elements = {
  board: document.getElementById("board"),
  status: document.getElementById("opening-status"),
  sizeButtons: [...document.querySelectorAll(".opening-size-buttons > button[data-board-size]")],
  resetBtn: document.getElementById("reset-btn"),
  randomBtn: document.getElementById("random-btn"),
  randomCoreBtn: document.getElementById("random-core-btn"),
  randomLeafBtn: document.getElementById("random-leaf-btn"),
  viewWinrateBtn: document.getElementById("view-winrate-btn"),
  countControls: document.getElementById("count-controls"),
  countVisitsBtn: document.getElementById("count-visits-btn"),
  countNodesBtn: document.getElementById("count-nodes-btn"),
  viewPriorBtn: document.getElementById("view-prior-btn"),
  currentLine: document.getElementById("current-line"),
  moveList: document.getElementById("move-list"),
  moveNav: document.getElementById("move-nav"),
  lineMeta: document.getElementById("line-meta"),
  boardLinks: document.getElementById("board-links"),
  metricLabel: document.getElementById("metric-label"),
}

const boardSvg = createBoardSvg(elements.board, document.getElementById("board-layer"))

const state = {
  showCoords: false,
  data: null,
  currentLine: "",
  lookupLine: "",
  displayRotation: 0,
  displaySwap: false,
  moves: [],
  cursor: 0,
  dataError: null,
  loading: null,
  viewGeneration: 0,
  overlayTextMode: "winrate",
  countMode: "nodes",
  boardSize: DEFAULT_BOARD_SIZE,
  randomMode: "core",
}

const overlayModeControls = createModeButtonGroup({
  state,
  field: "overlayTextMode",
  rows: [["winrate", elements.viewWinrateBtn], ["prior", elements.viewPriorBtn]],
  render,
})

const countControls = createModeButtonGroup({
  state,
  field: "countMode",
  rows: [["nodes", elements.countNodesBtn], ["visits", elements.countVisitsBtn]],
  render,
})

const randomModeControls = createModeButtonGroup({
  state,
  field: "randomMode",
  rows: [["core", elements.randomCoreBtn], ["leaf", elements.randomLeafBtn]],
  render: () => renderRandomMode(),
})

function currentBoardSize() {
  return Number(
    state.data?.board_size ||
      state.loading?.key ||
      state.boardSize ||
      DEFAULT_BOARD_SIZE,
  )
}

// Transpose and half-turn commute. The same transform maps a move in either direction.
function transformOpeningMove(move, size, rotation, transpose) {
  if (move === "pass" || move === "swap" || (!rotation && !transpose)) { return move }
  let { col, row } = parseCell(move)
  if (transpose) { [col, row] = [row, col] }
  if (rotation === 180) {
    col = size + 1 - col
    row = size + 1 - row
  }
  return formatCell(col, row)
}

function positionWithCursor(base) {
  const past = compactMoveStream(state.moves.slice(0, state.cursor))
  const future = compactMoveStream(state.moves.slice(state.cursor))
  return hexWorldUrlWithCursor(base, past, future)
}

function setHashFromLine() {
  replaceHash(!state.moves.length && state.boardSize === DEFAULT_BOARD_SIZE ? "" : positionWithCursor(state.boardSize))
}

function currentLineText() {
  const past = compactMoveStream(state.moves.slice(0, state.cursor))
  return hexWorldUrlWithCursor(currentBoardSize(), past)
}

function copyPositionText() { return positionWithCursor(currentBoardSize()) }

function sanitizeLine(line) { return normalizeLine(line, currentBoardSize()) }

function syncLookupState() {
  const line = state.currentLine
  const moves = state.moves.slice(0, state.cursor)
  const swap = moves[1] === "swap"
  if (swap) { moves.splice(1, 1) }
  const size = currentBoardSize()
  const rotations = state.displayRotation === 180 ? [180, 0] : [0, 180]
  for (const rotation of line ? rotations : [0]) {
    const lookupLine = moves.map((move, i) => transformOpeningMove(move, size, rotation, swap && i > 0)).join("")
    const node = openingNodeForLine(lookupLine)
    if (node) {
      state.lookupLine = lookupLine
      state.displayRotation = rotation
      state.displaySwap = swap
      return node
    }
  }
  state.lookupLine = line
  state.displayRotation = 0
  state.displaySwap = false
  return null
}

const {
  cancelDrag,
  navigation,
  goToLine,
  jumpToLine,
  resetLineHistory,
  renderLineMoveList,
} = createLineNavigator({
  state,
  board: elements.board,
  moveForDrop: (index, col, row) => index === 0 && state.moves[1] === "swap" && state.cursor >= 2
    ? formatCell(row, col)
    : formatCell(col, row),
  parseLine: parseMoves,
  formatLine,
  sanitizeLine,
  setHashFromLine,
  render,
})

function openingNodeForLine(line, data = state.data) {
  if (!data) { return null }
  const lineText = String(line || "")
  const cached = data.nodeByLine.get(lineText)
  if (cached) { return cached }
  const moves = parseMoves(lineText)
  if (lineText && moves.length === 0) { return null }
  let node = decodeOpeningNode(data, 0, "", 0)
  let currentLine = ""
  let ply = 0
  for (const move of moves) {
    const candidate = node.candidates.find((row) => row.move === move)
    if (!candidate) { return null }
    currentLine = candidate.childLine
    ply += 1
    node = decodeOpeningNode(data, candidate.childIndex, currentLine, ply)
  }
  return node
}

function replyWeight(row) {
  const visits = state.data.visits[row.childIndex]
  return 1 + (visits - 1) * Math.sqrt(Math.max(0.001, row.prior))
}

function replyFill(row, topWeight) {
  const r = Math.log(replyWeight(row)) / Math.log(Math.max(2, topWeight))
  return metricHeatFill(r ** 1.1 + Math.sqrt(r) * (row.tree_mover_winrate - 0.5), { exponent: 1 })
}

function renderBoard(node) {
  const boardSize = currentBoardSize()
  const priorMode = state.overlayTextMode === "prior"
  const candidates = node?.candidates || []
  let topWeight = 0
  const overlays = new Map()
  const rotations = state.currentLine ? [state.displayRotation] : [0, 180]
  if (!priorMode && state.currentLine) {
    for (const row of candidates) { topWeight = Math.max(topWeight, replyWeight(row)) }
  }
  for (const row of candidates) {
    const value = priorMode ? row.prior : row.tree_mover_winrate
    let fill = rgbText(OFF_WHITE_RGB)
    if (typeof value === "number") {
      fill = priorMode || !state.currentLine
        ? metricHeatFill(value)
        : replyFill(row, topWeight)
    }
    const secondaryText = priorMode ? "" : formatVisits(candidateCount(row))
    for (const rotation of rotations) {
      const move = transformOpeningMove(row.move, boardSize, rotation, state.displaySwap)
      const childLine = state.currentLine + move
      overlays.set(move, {
        fill,
        primaryText: typeof value === "number" ? numberText(100 * value) : "",
        secondaryText,
        onClick: () => goToLine(childLine),
      })
    }
  }
  return renderMoveTreeBoard({
    boardSvg,
    showCoords: state.showCoords,
    boardSize,
    currentLine: state.currentLine,
    overlays,
    nextMove: state.moves[state.cursor],
    priorMode,
    candidateStroke: priorMode ? GRID_EDGE : "none",
    draggable: true,
    onActivateLastStone: () => {
      if (state.cursor === 1) { goToLine(state.currentLine + "swap") }
      else { navigation.takeBackLastMove() }
    },
  })
}

function candidateCount(row) {
  if (state.countMode === "visits") return state.data.visits[row.childIndex]
  return 1 + openingDescendantCount(state.data, row.childIndex)
}

function lineMetaText(node) {
  if (!node) return formatSubtreeCount(0, !state.lookupLine)
  const visits = state.data.visits[node.index]
  const count = openingDescendantCount(state.data, node.index)
  return `${formatSubtreeCount(count, !state.lookupLine)} · ${formatVisits(visits)} visit${visits === 1 ? "" : "s"}`
}

function hexWorldUrlForCurrentPosition() {
  return positionWithCursor(`https://hexworld.org/board/#${currentBoardSize()}nc1`)
}

function renderMetricLabel() {
  if (!elements.metricLabel) { return }
  elements.metricLabel.textContent = state.overlayTextMode === "prior" ? "raw-NN priors" : "winrates"
}

function lineMetaStatusText(node) {
  if (state.dataError) { return `Data load failed: ${state.dataError}` }
  if (!state.data && state.loading) { return "Loading opening data..." }
  return lineMetaText(node)
}

function render() {
  cancelDrag()
  moveNavigation.sync({ atStart: state.cursor === 0, atEnd: state.cursor === state.moves.length })
  const node = syncLookupState()
  const board = renderBoard(node)
  setTurnStatus(elements.status, board.toPlay)
  setCopyButtonValue(elements.currentLine, currentLineText())
  renderLineMoveList(elements.moveList)
  renderMetricLabel()
  overlayModeControls.sync()
  countControls.sync()
  elements.countControls.hidden = state.overlayTextMode === "prior"
  elements.lineMeta.textContent = lineMetaStatusText(node)
  renderBoardLinks(elements.boardLinks, hexWorldUrlForCurrentPosition())
  renderBoardSizeButtons()
  renderRandomMode()
}

function renderRandomMode() { randomModeControls.sync() }

const ensureOpeningDataLoaded = createKeyedDataLoader({
  state,
  load: async (boardSize, signal) => {
    const buffer = await fetchStudyBundle(`./data/opening_index_${boardSize}.bin.gz`, signal)
    return normalizeLoadedData(buffer)
  },
  render,
})

function renderBoardSizeButtons() {
  syncPressedButtonGroup(
    elements.sizeButtons.map((button) => [Number(button.dataset.boardSize), button]),
    state.boardSize,
    (value, current) => Number(value) === Number(current),
  )
}

async function loadBoardSize(boardSize) {
  const size = Number(boardSize)
  if (!AVAILABLE_BOARD_SIZES.includes(size)) { return }
  overlayModeControls.set("winrate")
  if (size === Number(state.boardSize) && state.data && !state.loading && !state.dataError) {
    if (state.currentLine) { jumpToLine("") }
    return
  }
  await requestView({ boardSize: size, line: "" })
}

async function requestView({ boardSize, line = "", fullLine = null, updateHash = true }) {
  const size = Number(boardSize)
  if (!AVAILABLE_BOARD_SIZES.includes(size)) { return }
  const requestedLine = normalizeLine(line, size)
  const requestedFullLine = fullLine === null ? requestedLine : normalizeLine(fullLine, size)
  const viewGeneration = state.viewGeneration + 1
  state.viewGeneration = viewGeneration
  if (!state.data) {
    state.boardSize = size
    renderBoardSizeButtons()
  }
  const data = await ensureOpeningDataLoaded(size)
  if (viewGeneration !== state.viewGeneration) { return }
  if (!data || Number(data?.board_size || 0) !== size || Number(state.data?.board_size || 0) !== size) {
    render()
    return
  }
  state.boardSize = size
  state.dataError = null
  resetLineHistory(requestedLine, requestedFullLine)
  if (updateHash) { setHashFromLine() }
  render()
}

function parseOpeningPosition(hash) {
  return hash === null ? null : parseCompactCursorHash(hash, {
    isBoardSizeSupported: (size) => AVAILABLE_BOARD_SIZES.includes(size),
    defaultBoardSize: DEFAULT_BOARD_SIZE,
  })
}

function syncFromLocationHash() {
  const parsed = parseOpeningPosition(decodeLocationHash())
  if (!parsed?.valid) {
    replaceHash("")
    void requestView({ boardSize: DEFAULT_BOARD_SIZE, line: "", updateHash: false })
    return
  }
  void requestView({ boardSize: parsed.boardSize, line: parsed.line, fullLine: parsed.fullLine, updateHash: false })
}

function toggleSwap() {
  if (state.cursor === 1 && state.moves[0] !== "pass") {
    goToLine(state.currentLine + "swap")
  } else if (state.cursor === 2 && state.moves[1] === "swap") {
    navigation.goPrevious()
  }
}

async function loadRandomLine() {
  const viewGeneration = state.viewGeneration
  const data = await ensureOpeningDataLoaded(state.loading?.key ?? currentBoardSize())
  if (viewGeneration !== state.viewGeneration) { return }
  if (!data) {
    render()
    return
  }
  const kind = state.randomMode === "leaf" ? "leaf" : "core"
  const total = openingRandomLineCount(data, kind)
  if (total === 0) {
    render()
    return
  }
  const current = String(state.lookupLine || "")
  let nextLine
  do {
    const rank = Math.floor(Math.random() * total)
    nextLine = openingLineForRandomRank(data, kind, rank)
  } while (total > 1 && nextLine === current)
  jumpToLine(nextLine)
}

const moveNavigation = installMoveNavigation({
  container: elements.moveNav,
  ...navigation,
  setDisabled: setButtonDisabled,
})
elements.randomCoreBtn.addEventListener("click", () => { randomModeControls.set("core") })
elements.randomLeafBtn.addEventListener("click", () => { randomModeControls.set("leaf") })
elements.countVisitsBtn.addEventListener("click", () => { countControls.set("visits") })
elements.countNodesBtn.addEventListener("click", () => { countControls.set("nodes") })
elements.viewWinrateBtn?.addEventListener("click", () => { overlayModeControls.set("winrate") })
elements.viewPriorBtn?.addEventListener("click", () => { overlayModeControls.set("prior") })
for (const button of elements.sizeButtons) {
  const boardSize = Number(button.dataset.boardSize)
  button.addEventListener("click", (event) => {
    const href = boardSize === DEFAULT_BOARD_SIZE ? "./openings.html" : `./openings.html#${boardSize}`
    handlePageButtonClick(event, href, () => { void loadBoardSize(boardSize) })
  })
}
elements.resetBtn.addEventListener("click", () => { jumpToLine("") })
elements.randomBtn.addEventListener("click", () => { void loadRandomLine() })
elements.currentLine.addEventListener("click", () => { void copyButtonText(elements.currentLine, copyPositionText()) })
window.addEventListener("hashchange", () => { syncFromLocationHash() })
installPositionClipboard({
  copy: copyPositionText,
  paste(text) {
    const parsed = parseOpeningPosition(pastedHexPosition(text))
    if (!parsed?.valid) { return false }
    void requestView(parsed)
    return true
  },
})
installBoardShortcuts(state, () => renderBoard(syncLookupState()), {
  ...navigation,
  stepSize: createBoardSizeStep(AVAILABLE_BOARD_SIZES, () => state.loading?.key ?? currentBoardSize(), loadBoardSize),
  toggleSwap,
  toggleOverlayMode: overlayModeControls.toggle,
})

installSelectorTaps()
syncFromLocationHash()
