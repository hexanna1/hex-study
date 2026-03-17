const FAMILY_LABELS = Object.fromEntries(
  document.documentElement.dataset.josekiFamilies.split(",").map((entry) => entry.split(":")),
)
const AVAILABLE_FAMILIES = Object.keys(FAMILY_LABELS)
const DEFAULT_FAMILY = AVAILABLE_FAMILIES[0]
const HEX_SIZE = 26
const VIEW_PADDING = 40

const {
  copyButtonText,
  createKeyedDataLoader,
  createLineNavigator,
  createModeButtonGroup,
  installSelectorTaps,
  createSvgTools,
  fetchStudyBundle,
  formatVisits,
  formatSubtreeCount,
  handlePageButtonClick,
  installBoardShortcuts,
  installPositionClipboard,
  pastedPosition,
  installMoveNavigation,
  hexWorldUrlWithCursor,
  analysisHeatFill,
  lerpRgb,
  percentText,
  replaceHash,
  renderBoardLinks,
  rgbText,
  decodeLocationHash,
  closeHashBlock,
  setButtonDisabled,
  setCopyButtonValue,
  setTurnStatus,
  setSvgViewBoxFromPixels,
  syncPressedButtonGroup,
  THEME,
} = window.HexStudyUI
const { BLUE_RGB, GRID_EDGE, OFF_WHITE_RGB, RED_RGB, TEXT_ON_DARK_RGB } = THEME

const {
  LOCAL_BOARD_SIZE,
  parseEntries,
  normalizeLineForFamily,
  normalizeLoadedData,
  findJosekiNode,
  formatLine,
  localToDisplay,
  displayToLocal,
  displayCellInLocalRegion,
  josekiLineForRandomRank,
} = window.createJosekiCodec(AVAILABLE_FAMILIES)

const TENUKI_POINT = { col: -1, row: Math.round((2 * LOCAL_BOARD_SIZE) / 3) }
const BOARD_POINTS = Object.fromEntries(AVAILABLE_FAMILIES.map((family) => {
  const points = []
  for (let row = 1; row <= LOCAL_BOARD_SIZE; row += 1) {
    for (let col = 1; col <= LOCAL_BOARD_SIZE; col += 1) {
      if (displayCellInLocalRegion(col, row, family)) { points.push({ col, row }) }
    }
  }
  return [family, points]
}))

const elements = {
  board: document.getElementById("board"),
  status: document.getElementById("joseki-status"),
  familyButtons: [...document.querySelectorAll("button[data-family]")],
  randomCoreBtn: document.getElementById("random-core-btn"),
  randomLeafBtn: document.getElementById("random-leaf-btn"),
  resetBtn: document.getElementById("reset-btn"),
  randomBtn: document.getElementById("random-btn"),
  currentLine: document.getElementById("current-line"),
  moveList: document.getElementById("move-list"),
  moveNav: document.getElementById("move-nav"),
  lineMeta: document.getElementById("line-meta"),
  boardLinks: document.getElementById("board-links"),
}

const {
  appendHex,
  appendLine,
  appendStackedText,
  appendText,
  beginFrame,
  endFrame,
  hexCorner,
  pointToPixel,
  setHoverTurn,
} = createSvgTools({
  board: elements.board,
  layer: document.getElementById("board-layer"),
  hexSize: HEX_SIZE,
  defaultFill: rgbText(OFF_WHITE_RGB),
  defaultStroke: GRID_EDGE,
  defaultStrokeWidth: "0.75",
})

const state = {
  showCoords: false,
  data: null,
  currentLine: "",
  family: DEFAULT_FAMILY,
  dataError: null,
  loading: null,
  viewGeneration: 0,
  randomMode: "core",
  moves: [],
  cursor: 0,
  boardViewFamily: null,
}

function inferFamilyFromLine(line) {
  const match = /^([AO])\[/.exec(String(line || "").trim())
  return match ? match[1] : null
}

function rootFamilyFromLine(line) {
  const match = /^([AO])$/.exec(String(line || "") .trim() .toUpperCase())
  return match ? match[1] : null
}

function currentFamily() {
  return (
    inferFamilyFromLine(state.currentLine) ||
    (!state.data && state.loading?.key) ||
    state.family ||
    DEFAULT_FAMILY
  )
}

function normalizeRequestedLineForFamily(line, family) {
  const raw = String(line || "").trim()
  if (!raw) { return "" }
  if (rootFamilyFromLine(raw)) { return "" }
  return normalizeLineForFamily(raw, family)
}

function josekiNodeForLine(line, entries) {
  if (state.data?.family !== currentFamily()) { return null }
  return findJosekiNode(state.data, line, entries)
}

function lineMetaText(node) {
  const count = node ? state.data.descendantCounts[node.index] : 0
  return formatSubtreeCount(count)
}

function childSubtreeCount(candidate) {
  return candidate.childIndex === null ? 0 : 1 + state.data.descendantCounts[candidate.childIndex]
}

function familyMoveToCell(family, move, boardSize) {
  const x = Number(move[0])
  const y = Number(move[1])
  const size = Number(boardSize)
  return globalThis.HexPosition.formatCell(family === "O" ? y : size - y + 1, size - x + 1)
}

function hexWorldMoveStream(entries, family, boardSize) {
  return entries.map((entry) => (entry ? familyMoveToCell(family, entry, boardSize) : ":p")).join("")
}

function renderPositionLinks(family, entries) {
  const boardSize = Number(state.data?.board_size || 19)
  const futureEntries = state.moves.slice(state.cursor)
  const past = hexWorldMoveStream(entries, family, boardSize)
  const future = hexWorldMoveStream(futureEntries, family, boardSize)
  renderBoardLinks(elements.boardLinks, hexWorldUrlWithCursor(`https://hexworld.org/board/#${boardSize}c1`, past, future))
}

function moveText(entry) { return entry ? `${entry[0]}-${entry[1]}` : "tenuki" }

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
  moveForDrop: (_, col, row) => displayToLocal(col, row, state.family),
  parseLine: (line) => parseEntries(line, state.family),
  formatLine: (entries) => formatLine(state.family, entries),
  sanitizeLine: (line) => normalizeLineForFamily(line, state.family),
  setHashFromLine,
  render,
})

const randomModeControls = createModeButtonGroup({
  state,
  field: "randomMode",
  rows: [["core", elements.randomCoreBtn], ["leaf", elements.randomLeafBtn]],
  render: () => renderRandomMode(),
})

function boardPointsForLine(candidates, family, entries) {
  const stones = []
  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i]
    if (!entry) { continue }
    const point = localToDisplay(entry, family)
    const color = i % 2 === 0 ? "red" : "blue"
    const base = color === "red" ? RED_RGB : BLUE_RGB
    stones.push({
      col: point.col,
      row: point.row,
      color,
      ply: i + 1,
      isLast: entries.length === i + 1,
      textColor: rgbText(entries.length === i + 1 ? TEXT_ON_DARK_RGB : lerpRgb(base, TEXT_ON_DARK_RGB, 0.45)),
    })
  }
  const overlays = []
  let tenuki = null
  for (const row of candidates) {
    const { childLine, stone_fraction: stoneFraction } = row
    const count = childSubtreeCount(row)
    if (row.kind === "local") {
      const point = localToDisplay(row.local, family)
      overlays.push({ ...point, stoneFraction, childLine, count })
    } else {
      tenuki = { stoneFraction, childLine, count }
    }
  }
  return { stones, overlays, tenuki }
}

function setupViewBox(family) {
  if (state.boardViewFamily === family) { return }
  state.boardViewFamily = family
  const pixels = [pointToPixel(TENUKI_POINT.col, TENUKI_POINT.row)]
  for (const { col, row } of BOARD_POINTS[family]) { pixels.push(pointToPixel(col, row)) }
  setSvgViewBoxFromPixels(elements.board, pixels, VIEW_PADDING)
}

function toggleTenuki() {
  const entries = state.moves.slice(0, state.cursor)
  if (entries.at(-1) === null) {
    navigation.takeBackLastMove()
    return
  }
  const node = josekiNodeForLine(state.currentLine, entries)
  const childLine = node?.candidates.find((candidate) => candidate.kind === "tenuki")?.childLine
  if (childLine) { goToLine(childLine) }
}

function renderBoard(candidates, family, entries) {
  setupViewBox(family)
  const toPlay = entries.length % 2 === 0 ? "red" : "blue"
  setHoverTurn(toPlay)
  const { stones, overlays, tenuki } = boardPointsForLine(candidates, family, entries)
  const next = state.moves[state.cursor]
  const nextPoint = next && localToDisplay(next, family)
  const lastWasTenuki = entries.at(-1) === null
  let topChildSubtreeCount = tenuki?.count ?? 0
  for (const overlay of overlays) {
    topChildSubtreeCount = Math.max(topChildSubtreeCount, overlay.count)
  }
  const stoneByKey = new Map(stones.map((stone) => [`${stone.col},${stone.row}`, stone]))
  const overlayByKey = new Map(overlays.map((overlay) => [`${overlay.col},${overlay.row}`, overlay]))

  function candidateFill(candidate) {
    return analysisHeatFill({ weight: candidate.count, topWeight: topChildSubtreeCount, value: candidate.stoneFraction })
  }

  beginFrame({ cacheShapes: true })
  for (const { col, row } of BOARD_POINTS[family]) {
    const key = `${col},${row}`
    const stone = stoneByKey.get(key) || null
    const overlay = overlayByKey.get(key) || null
    let fill = rgbText(OFF_WHITE_RGB)
    if (overlay) { fill = candidateFill(overlay) }
    if (stone) { fill = stone.color === "red" ? rgbText(RED_RGB) : rgbText(BLUE_RGB) }
    const hitClasses = ["board-hover-hit"]
    const onClick =
      overlay
        ? () => { goToLine(overlay.childLine) }
        : stone && stone.isLast && state.currentLine
          ? navigation.takeBackLastMove
          : null
    if (stone) hitClasses.push("board-drag-hit")
    if (onClick) { hitClasses.push("clickable") }
    if (overlay && !stone) { hitClasses.push("hoverable") }
    appendHex(col, row, {
      fill: "transparent",
      stroke: "none",
      className: hitClasses.join(" "),
      boardPoint: true,
      attributes: stone ? { "data-ply": stone.ply } : null,
      size: HEX_SIZE,
      onClick,
    })
    const hex = appendHex(col, row, {
      nextMove: nextPoint?.col === col && nextPoint.row === row,
      fill,
      className: `${overlay ? "board-hex candidate" : "board-hex"} board-hex-face`,
      stroke: overlay ? "none" : GRID_EDGE,
    })
    if (state.showCoords) {
      appendText(hex.cx, hex.cy, moveText(displayToLocal(col, row, family)), "cell-text", stone?.textColor)
    } else if (stone) {
      appendText(hex.cx, hex.cy, String(stone.ply), "cell-text", stone.textColor)
    } else if (overlay) {
      appendStackedText(
        hex.cx,
        hex.cy,
        percentText(overlay.stoneFraction),
        formatVisits(overlay.count),
      )
    }
  }
  const tenukiOnClick =
    lastWasTenuki
      ? navigation.takeBackLastMove
      : tenuki && tenuki.childLine
        ? () => { goToLine(tenuki.childLine) }
        : null
  const tenukiHitClasses = ["board-hover-hit"]
  if (tenukiOnClick) { tenukiHitClasses.push("clickable") }
  if (tenuki?.childLine) { tenukiHitClasses.push("hoverable") }
  appendHex(TENUKI_POINT.col, TENUKI_POINT.row, {
    fill: "transparent",
    stroke: "none",
    className: tenukiHitClasses.join(" "),
    size: HEX_SIZE,
    onClick: tenukiOnClick,
  })
  const tenukiHex = appendHex(TENUKI_POINT.col, TENUKI_POINT.row, {
    nextMove: next === null,
    fill: lastWasTenuki
      ? toPlay === "blue"
        ? rgbText(RED_RGB)
        : rgbText(BLUE_RGB)
      : tenuki && tenuki.childLine
        ? candidateFill(tenuki)
        : rgbText(OFF_WHITE_RGB),
    className: tenuki?.childLine ? "board-hex candidate board-hex-face" : "board-hex board-hex-face",
    stroke: lastWasTenuki ? "none" : GRID_EDGE,
    onClick: tenukiOnClick,
  })
  appendText(tenukiHex.cx, tenukiHex.cy - HEX_SIZE * 1.28, "Tenuki", "tenuki-label")
  if (lastWasTenuki) {
    appendText(tenukiHex.cx, tenukiHex.cy, String(entries.length), "cell-text", rgbText(TEXT_ON_DARK_RGB))
  } else if (tenuki) {
    if (tenuki.childLine) {
      appendStackedText(
        tenukiHex.cx,
        tenukiHex.cy,
        percentText(tenuki.stoneFraction),
        formatVisits(tenuki.count),
      )
    } else { appendText(tenukiHex.cx, tenukiHex.cy, percentText(tenuki.stoneFraction)) }
  }
  const borderWidth = 4
  const red = rgbText(RED_RGB)
  const blue = rgbText(BLUE_RGB)
  if (family === "O") {
    for (let col = 1; col <= LOCAL_BOARD_SIZE; col += 1) {
      if (!displayCellInLocalRegion(col, LOCAL_BOARD_SIZE, family)) { continue }
      const [cx, cy] = pointToPixel(col, LOCAL_BOARD_SIZE)
      const c3 = hexCorner(cx, cy, HEX_SIZE - 1.5, 3)
      const c2 = hexCorner(cx, cy, HEX_SIZE - 1.5, 2)
      const c1 = hexCorner(cx, cy, HEX_SIZE - 1.5, 1)
      appendLine(c3[0], c3[1], c2[0], c2[1], red, borderWidth)
      appendLine(c2[0], c2[1], c1[0], c1[1], red, borderWidth)
    }
    for (let row = 1; row <= LOCAL_BOARD_SIZE; row += 1) {
      if (!displayCellInLocalRegion(1, row, family)) { continue }
      const [cx, cy] = pointToPixel(1, row)
      const c2 = hexCorner(cx, cy, HEX_SIZE - 1.5, 2)
      const c3 = hexCorner(cx, cy, HEX_SIZE - 1.5, 3)
      const c4 = hexCorner(cx, cy, HEX_SIZE - 1.5, 4)
      appendLine(c2[0], c2[1], c3[0], c3[1], blue, borderWidth)
      appendLine(c3[0], c3[1], c4[0], c4[1], blue, borderWidth)
    }
  } else {
    for (let col = 1; col <= LOCAL_BOARD_SIZE; col += 1) {
      const [cx, cy] = pointToPixel(col, LOCAL_BOARD_SIZE)
      const c3 = hexCorner(cx, cy, HEX_SIZE - 1.5, 3)
      const c2 = hexCorner(cx, cy, HEX_SIZE - 1.5, 2)
      const c1 = hexCorner(cx, cy, HEX_SIZE - 1.5, 1)
      appendLine(c3[0], c3[1], c2[0], c2[1], red, borderWidth)
      appendLine(c2[0], c2[1], c1[0], c1[1], red, borderWidth)
    }
    for (let row = 1; row <= LOCAL_BOARD_SIZE; row += 1) {
      const [cx, cy] = pointToPixel(LOCAL_BOARD_SIZE, row)
      const c5 = hexCorner(cx, cy, HEX_SIZE - 1.5, 5)
      const c0 = hexCorner(cx, cy, HEX_SIZE - 1.5, 0)
      const c1 = hexCorner(cx, cy, HEX_SIZE - 1.5, 1)
      appendLine(c5[0], c5[1], c0[0], c0[1], blue, borderWidth)
      appendLine(c0[0], c0[1], c1[0], c1[1], blue, borderWidth)
    }
  }
  endFrame()
}

function setHashFromLine(line) {
  const family = inferFamilyFromLine(line) || state.family || DEFAULT_FAMILY
  const hash = line ? `#${line}` : family === DEFAULT_FAMILY ? "" : `#${family}`
  replaceHash(hash)
}

function renderFamilyButtons() {
  syncPressedButtonGroup(
    elements.familyButtons.map((button) => [button.dataset.family, button]),
    currentFamily(),
  )
}

function lineMetaStatusText(node) {
  if (state.dataError) { return `Data load failed: ${state.dataError}` }
  if (!state.data && state.loading) { return "Loading joseki data..." }
  return lineMetaText(node)
}

function render() {
  cancelDrag()
  const family = currentFamily()
  const entries = state.moves.slice(0, state.cursor)
  moveNavigation.sync({ atStart: state.cursor === 0, atEnd: state.cursor === state.moves.length })
  const node = josekiNodeForLine(state.currentLine, entries)
  const toPlay = entries.length % 2 === 0 ? "red" : "blue"
  setTurnStatus(elements.status, toPlay)
  setCopyButtonValue(elements.currentLine, currentLineText())
  renderLineMoveList(elements.moveList, moveText)
  elements.lineMeta.textContent = lineMetaStatusText(node)
  renderPositionLinks(family, entries)
  renderFamilyButtons()
  renderRandomMode()
  renderBoard(node?.candidates ?? [], family, entries)
}

const ensureJosekiDataLoaded = createKeyedDataLoader({
  state,
  load: async (family, signal) => {
    const buffer = await fetchStudyBundle(`./data/joseki_${family.toLowerCase()}.bin.gz`, signal)
    return normalizeLoadedData(buffer)
  },
  render,
})

function parseJosekiPosition(line) {
  if (line === null) { return { valid: false, family: DEFAULT_FAMILY, line: "" } }
  if (!line) { return { valid: true, family: DEFAULT_FAMILY, line: "" } }
  const rootFamily = rootFamilyFromLine(line)
  if (rootFamily) { return { valid: true, family: rootFamily, line: "" } }
  const family = inferFamilyFromLine(line)
  const closed = closeHashBlock(line, "]")
  const normalized = family ? normalizeRequestedLineForFamily(closed, family) : ""
  if (!normalized) {
    return { valid: false, family: DEFAULT_FAMILY, line: "" }
  }
  return { valid: true, family, line: normalized, repaired: closed !== line }
}

function syncFromLocationHash() {
  const requested = parseJosekiPosition(decodeLocationHash()?.trim() ?? null)
  if (!requested.valid) {
    replaceHash("")
    void requestView({ family: DEFAULT_FAMILY, line: "", updateHash: false })
    return
  }
  if (requested.repaired) { replaceHash(requested.line) }
  void requestView({ family: requested.family, line: requested.line, updateHash: false })
}

async function requestView({ family, line = "", updateHash = true }) {
  const requestedFamily = String(family || state.family || DEFAULT_FAMILY) .trim() .toUpperCase()
  if (!AVAILABLE_FAMILIES.includes(requestedFamily)) { return }
  const requestedLine = normalizeRequestedLineForFamily(line, requestedFamily)
  const viewGeneration = state.viewGeneration + 1
  state.viewGeneration = viewGeneration
  if (!state.data) { state.family = requestedFamily }
  const loaded = await ensureJosekiDataLoaded(requestedFamily)
  if (viewGeneration !== state.viewGeneration) { return }
  if (
    !loaded ||
    String(loaded?.family || "") !== requestedFamily ||
    String(state.data?.family || "") !== requestedFamily
  ) {
    render()
    return
  }
  state.family = requestedFamily
  state.dataError = null
  resetLineHistory(requestedLine)
  if (updateHash) { setHashFromLine(state.currentLine) }
  render()
}

function currentLineText() { return state.currentLine || currentFamily() }

async function goRandom() {
  const viewGeneration = state.viewGeneration
  const loaded = await ensureJosekiDataLoaded(state.loading?.key ?? currentFamily())
  if (viewGeneration !== state.viewGeneration) { return }
  if (!loaded) {
    render()
    return
  }
  const data = loaded
  const kind = state.randomMode === "leaf" ? "leaf" : "core"
  const allCount = (kind === "leaf" ? data.leafCounts : data.coreCounts)[data.rootIndex]
  const localCount = (kind === "leaf" ? data.localLeafDescendants : data.localCoreDescendants)[data.rootIndex]
  const count = localCount || allCount
  if (!count) {
    render()
    return
  }
  let line
  do {
    const rank = Math.floor(Math.random() * count)
    line = josekiLineForRandomRank(data, kind, localCount > 0, rank)
  } while (count > 1 && line === state.currentLine)
  jumpToLine(line)
}

function handleFamilyButtonClick(family) {
  if (currentFamily() === family && state.data && !state.loading && !state.dataError) {
    if (state.currentLine) { jumpToLine("") }
    return
  }
  void requestView({ family, line: "" })
}

function renderRandomMode() { randomModeControls.sync() }

for (const button of elements.familyButtons) {
  const family = button.dataset.family
  button.addEventListener("click", (event) => {
    const href = family === DEFAULT_FAMILY ? "./joseki.html" : `./joseki.html#${family}`
    handlePageButtonClick(event, href, () => handleFamilyButtonClick(family))
  })
}
const moveNavigation = installMoveNavigation({
  container: elements.moveNav,
  ...navigation,
  setDisabled: setButtonDisabled,
})
elements.randomCoreBtn.addEventListener("click", () => { randomModeControls.set("core") })
elements.randomLeafBtn.addEventListener("click", () => { randomModeControls.set("leaf") })
elements.resetBtn.addEventListener("click", () => { jumpToLine("") })
elements.randomBtn.addEventListener("click", () => { void goRandom() })
elements.currentLine.addEventListener("click", () => { void copyButtonText(elements.currentLine, currentLineText()) })
window.addEventListener("hashchange", () => { syncFromLocationHash() })
installPositionClipboard({
  copy: currentLineText,
  paste(text) {
    const requested = parseJosekiPosition(pastedPosition(text, /(?:^|\/)joseki\.html(?:\?.*)?$/i))
    if (!requested.valid) { return false }
    void requestView(requested)
    return true
  },
})
installBoardShortcuts(state, () => {
  const entries = state.moves.slice(0, state.cursor)
  const node = josekiNodeForLine(state.currentLine, entries)
  renderBoard(node?.candidates ?? [], currentFamily(), entries)
}, { ...navigation, toggleTenuki })

async function main() {
  installSelectorTaps()
  syncFromLocationHash()
}

void main()
