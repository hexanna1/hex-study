const AVAILABLE_BOARD_SIZES = document.documentElement.dataset.openingBoardSizes.split(",").map(Number)
const DEFAULT_BOARD_SIZE = AVAILABLE_BOARD_SIZES[0]
const {
  copyButtonText,
  decodeLocationHash,
  replaceHash,
  createKeyedDataLoader,
  createLineNavigator,
  createModeButtonGroup,
  installSelectorTaps,
  fetchStudyBundle,
  formatVisits,
  handlePageButtonClick,
  handleStandardKeydown,
  installMoveNavigation,
  hexWorldUrlWithCursor,
  analysisHeatFill,
  metricHeatFill,
  renderBoardLinks,
  rgbText,
  setButtonDisabled,
  setCopyButtonValue,
  setTurnStatus,
  shouldIgnoreGlobalKeydown,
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
  viewPriorBtn: document.getElementById("view-prior-btn"),
  currentLine: document.getElementById("current-line"),
  moveList: document.getElementById("move-list"),
  moveNav: document.getElementById("move-nav"),
  lineMeta: document.getElementById("line-meta"),
  boardLinks: document.getElementById("board-links"),
  metricLabel: document.getElementById("metric-label"),
}

const boardSvg = createBoardSvg(elements.board)

const state = {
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
  boardSize: DEFAULT_BOARD_SIZE,
  randomMode: "core",
}

const overlayModeControls = createModeButtonGroup({
  state,
  field: "overlayTextMode",
  rows: [["winrate", elements.viewWinrateBtn], ["prior", elements.viewPriorBtn]],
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

function setHashFromLine() {
  const size = state.boardSize
  const past = compactMoveStream(state.moves.slice(0, state.cursor))
  const future = compactMoveStream(state.moves.slice(state.cursor))
  if (future) { replaceHash(`${size},${past},${future}`) }
  else if (past) { replaceHash(`${size},${past}`) }
  else { replaceHash(size === DEFAULT_BOARD_SIZE ? "" : String(size)) }
}

function currentLineText() {
  const size = currentBoardSize()
  const past = compactMoveStream(state.moves.slice(0, state.cursor))
  return past ? `${size},${past}` : String(size)
}

function sanitizeLine(line) { return normalizeLine(line, currentBoardSize()) }

function syncLookupState() {
  const line = state.currentLine
  const moves = state.moves.slice(0, state.cursor)
  const swap = moves[1] === "swap"
  // Virtual swap leaves the first move alone and transposes subsequent moves.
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
  deleteFromCursor,
  goFirst,
  goLast,
  goNext,
  goPrevious,
  goToLine,
  jumpToLine,
  resetLineHistory,
  renderLineMoveList,
} = createLineNavigator({
  state,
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
  let node = decodeOpeningNode(data, 0, "", null, 0)
  let currentLine = ""
  let ply = 0
  for (const move of moves) {
    const candidate = node.candidates.find((row) => row.move === move)
    if (!candidate || candidate.childIndex === null) { return null }
    currentLine = candidate.childLine
    ply += 1
    node = decodeOpeningNode(data, candidate.childIndex, currentLine, candidate.redMetric, ply)
  }
  return node
}

function renderBoard(node) {
  const boardSize = currentBoardSize()
  const priorMode = state.overlayTextMode === "prior"
  const candidates = node?.candidates || []
  let topWeight = 0
  const overlays = new Map()
  const rotations = state.currentLine ? [state.displayRotation] : [0, 180]
  if (!priorMode && state.currentLine) {
    for (const row of candidates) { topWeight = Math.max(topWeight, childSubtreeCount(row)) }
  }
  for (const row of candidates) {
    const weight = priorMode ? 0 : childSubtreeCount(row)
    const value = priorMode ? row.prior : row.tree_mover_winrate
    let fill = rgbText(OFF_WHITE_RGB)
    if (typeof value === "number") {
      fill = priorMode || !state.currentLine ? metricHeatFill(value) : analysisHeatFill({ weight, topWeight, value })
    }
    for (const rotation of rotations) {
      const move = transformOpeningMove(row.move, boardSize, rotation, state.displaySwap)
      const childLine = state.currentLine + move
      overlays.set(move, {
        fill,
        primaryText: typeof value === "number" ? numberText(100 * value) : "",
        secondaryText: priorMode ? "" : formatVisits(weight),
        onClick: () => goToLine(childLine),
      })
    }
  }
  return renderMoveTreeBoard({
    boardSvg,
    boardSize,
    currentLine: state.currentLine,
    overlays,
    priorMode,
    candidateStroke: priorMode ? GRID_EDGE : "none",
    onActivateLastStone: () => {
      if (state.cursor === 1) { goToLine(state.currentLine + "swap") }
      else { deleteFromCursor() }
    },
  })
}

function childSubtreeCount(row) {
  return Number.isInteger(row.childIndex) ? 1 + openingDescendantCount(state.data, row.childIndex) : 1
}

function lineMetaText(node) {
  const count = node ? openingDescendantCount(state.data, node.index) : 0
  const base = `${formatVisits(count)} continuation${count === 1 ? "" : "s"} in subtree`
  return state.lookupLine ? base : `${base} (excl. symmetry)`
}

function hexWorldUrlForCurrentPosition() {
  const boardSize = Number(state.data?.board_size || state.boardSize || DEFAULT_BOARD_SIZE)
  const base = `https://hexworld.org/board/#${boardSize}nc1`
  const past = compactMoveStream(state.moves.slice(0, state.cursor))
  const future = compactMoveStream(state.moves.slice(state.cursor))
  return hexWorldUrlWithCursor(base, past, future)
}

function renderMetricLabel() {
  if (!elements.metricLabel) { return }
  elements.metricLabel.textContent = state.overlayTextMode === "prior" ? "raw-NN priors" : "weighted winrates"
}

function lineMetaStatusText(node) {
  if (state.dataError) { return `Data load failed: ${state.dataError}` }
  if (!state.data && state.loading) { return "Loading opening data..." }
  return lineMetaText(node)
}

function render() {
  moveNavigation.sync({ atStart: state.cursor === 0, atEnd: state.cursor === state.moves.length })
  const node = syncLookupState()
  const board = renderBoard(node)
  setTurnStatus(elements.status, board.toPlay)
  setCopyButtonValue(elements.currentLine, currentLineText())
  renderLineMoveList(elements.moveList)
  renderMetricLabel()
  overlayModeControls.sync()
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

function syncFromLocationHash() {
  const hash = decodeLocationHash()
  const parsed = hash === null ? null : parseCompactCursorHash(hash, {
    isBoardSizeSupported: (size) => AVAILABLE_BOARD_SIZES.includes(size),
    defaultBoardSize: DEFAULT_BOARD_SIZE,
  })
  if (!parsed?.valid) {
    replaceHash("")
    void requestView({ boardSize: DEFAULT_BOARD_SIZE, line: "", updateHash: false })
    return
  }
  void requestView({ boardSize: parsed.boardSize, line: parsed.line, fullLine: parsed.fullLine, updateHash: false })
}

async function copyCurrentLine() { await copyButtonText(elements.currentLine, currentLineText()) }

function handleSwapShortcut(event) {
  if (shouldIgnoreGlobalKeydown(event)) { return false }
  if (!(event.key === "s" || event.key === "S")) { return false }
  if (state.cursor === 1 && state.moves[0] !== "pass") {
    event.preventDefault()
    goToLine(state.currentLine + "swap")
    return true
  }
  if (state.cursor === 2 && state.moves[1] === "swap") {
    event.preventDefault()
    goPrevious()
    return true
  }
  return false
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
  goFirst,
  goPrevious,
  goNext,
  goLast,
  setDisabled: setButtonDisabled,
})
elements.randomCoreBtn.addEventListener("click", () => { randomModeControls.set("core") })
elements.randomLeafBtn.addEventListener("click", () => { randomModeControls.set("leaf") })
elements.viewWinrateBtn?.addEventListener("click", () => { overlayModeControls.set("winrate") })
elements.viewPriorBtn?.addEventListener("click", () => { overlayModeControls.set("prior") })
for (const button of elements.sizeButtons) {
  const boardSize = Number(button.dataset.boardSize)
  button.addEventListener("click", (event) => {
    const href = boardSize === DEFAULT_BOARD_SIZE ? "./openings.html" : `./openings.html#${boardSize}`
    handlePageButtonClick(event, href, () => {
      overlayModeControls.set("winrate")
      void loadBoardSize(boardSize)
    })
  })
}
elements.resetBtn.addEventListener("click", () => { jumpToLine("") })
elements.randomBtn.addEventListener("click", () => { void loadRandomLine() })
elements.currentLine.addEventListener("click", () => { void copyCurrentLine() })
window.addEventListener("hashchange", () => { syncFromLocationHash() })
window.addEventListener("keydown", (event) => {
  if (handleSwapShortcut(event)) { return }
  handleStandardKeydown(event, {
    newGame: () => jumpToLine(""),
    toggleOverlayMode: overlayModeControls.toggle,
    goPrevious,
    goNext,
    goFirst,
    goLast,
    canDelete: () => state.moves.length > 0,
    deleteFromCursor,
  })
})

installSelectorTaps()
syncFromLocationHash()
