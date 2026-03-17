const SVG_NS = "http://www.w3.org/2000/svg"
const BUNDLE_MAGIC = "HMB"
const BUNDLE_HEADER_SIZE = 7
const PACKED_OPTIONAL_NULL = 1023
const MOVE_PASS = 65534
const MOVE_SWAP = 65535
const { createBoardSvg, renderMoveTreeBoard, renderSideActionHex, swapControlPoint } = window.HexMoveTree
const {
  cellIdToMove,
  compactMove,
  parseCompactCursorHash,
  materializeBoardState,
  parseMoves,
} = globalThis.HexPosition
const {
  createModeButtonGroup,
  installSelectorTaps,
  decodeLocationHash,
  decodeOptionalThousandths,
  fetchStudyBundle,
  analysisHeatFill,
  metricHeatFill,
  formatVisits,
  installBoardShortcuts,
  installPositionClipboard,
  pastedHexPosition,
  pastedPosition,
  hexWorldUrlWithCursor,
  installMoveNavigation,
  navButtonDisabled,
  percentText,
  readAsciiMagic,
  replaceHash,
  renderBoardLinks,
  renderMoveList,
  rgbText,
  setNavButtonDisabled,
  setTurnStatus,
  shouldIgnoreGlobalKeydown,
  THEME,
} = window.HexStudyUI
const { BLUE_RGB, OFF_WHITE_RGB, RED_RGB } = THEME

const elements = {
  board: document.getElementById("board"),
  status: document.getElementById("match-status"),
  gameSelect: document.getElementById("game-select"),
  viewWinrateBtn: document.getElementById("view-winrate-btn"),
  viewPriorBtn: document.getElementById("view-prior-btn"),
  playerNames: document.getElementById("player-names"),
  moveList: document.getElementById("move-list"),
  matchNav: document.getElementById("match-nav"),
  gamePrevBtn: document.getElementById("game-prev-btn"),
  gameNextBtn: document.getElementById("game-next-btn"),
  shortcutHint: document.getElementById("shortcut-hint"),
  externalLinks: document.getElementById("external-links"),
  evalGraphWrap: document.getElementById("eval-graph-wrap"),
  evalGraph: document.getElementById("eval-graph"),
  evalGraphTooltip: document.getElementById("eval-graph-tooltip"),
}

const boardSvg = createBoardSvg(elements.board)
const graphPreviewLabel = document.createElement("p")
const graphPreviewSvg = createSvgNode("svg")
elements.evalGraphTooltip.append(graphPreviewLabel, graphPreviewSvg)
let graphPreviewPoint = null

const state = {
  showCoords: false,
  games: [],
  gamesByIndex: new Map(),
  dataError: null,
  currentGameIndex: null,
  currentStepIndex: 0,
  overlayTextMode: "winrate",
}

const overlayModeControls = createModeButtonGroup({
  state,
  field: "overlayTextMode",
  rows: [["winrate", elements.viewWinrateBtn], ["prior", elements.viewPriorBtn]],
  render: () => render(),
})

function createSvgNode(tagName) { return document.createElementNS(SVG_NS, tagName) }

function currentGame() { return state.gamesByIndex.get(Number(state.currentGameIndex)) || null }

function currentStep(game = currentGame()) { return game?.steps[state.currentStepIndex] || null }

function currentLine(game = currentGame()) { return currentStep(game)?.line || "" }

function currentNode(game = currentGame()) { return currentStep(game)?.node || null }

function setHashState() {
  const game = currentGame()
  if (!game) { return }
  const suffix = state.currentStepIndex === defaultCursorStepIndex(game) ? "" : `:${state.currentStepIndex}`
  replaceHash(`${game.game_index}${suffix}`)
}

function parseHashState(decodedHash) {
  const hasHash = Boolean(decodedHash)
  if (decodedHash === null) { return { gameIndex: null, stepIndex: null, hasHash, valid: false } }
  const raw = typeof decodedHash === "string" ? decodedHash.trim().toLowerCase() : ""
  if (!raw) { return { gameIndex: null, stepIndex: null, hasHash, valid: true } }
  const match = /^([1-9][0-9]*)(?::([0-9]+))?$/.exec(raw)
  if (!match) { return { gameIndex: null, stepIndex: null, hasHash, valid: false } }
  return {
    gameIndex: Number(match[1]),
    stepIndex: match[2] === undefined ? null : Number(match[2]),
    hasHash,
    valid: true,
  }
}

function overlayValue(candidate, side) {
  if (state.overlayTextMode === "prior") { return candidate?.prior }
  if (typeof candidate?.red_winrate !== "number") { return null }
  return side === "blue" ? 1.0 - candidate.red_winrate : candidate.red_winrate
}

function overlayFill(candidate, side, topVisits) {
  const value = overlayValue(candidate, side)
  if (typeof value !== "number") { return rgbText(OFF_WHITE_RGB) }
  if (state.overlayTextMode === "prior") { return metricHeatFill(value) }
  return analysisHeatFill({ weight: candidate.visits ?? 0, topWeight: topVisits, value })
}

function overlayVisits(candidate) {
  return state.overlayTextMode === "winrate" ? formatVisits(candidate?.visits) : ""
}

function setCursorStep(index) {
  const game = currentGame()
  if (!game || !Number.isInteger(index) || index < 0 || index >= game.steps.length) { return false }
  state.currentStepIndex = index
  setHashState()
  render()
  return true
}

function goPrevious() { return setCursorStep(state.currentStepIndex - 1) }
function goNext() { return setCursorStep(state.currentStepIndex + 1) }
function goFirst() { setCursorStep(0) }
function goLast() { setCursorStep((currentGame()?.steps.length || 0) - 1) }

function normalizeStepIndex(game, stepIndex) {
  const idx = Number(stepIndex)
  if (!Number.isInteger(idx) || idx < 0 || idx >= game.steps.length) { return 0 }
  return idx
}

function defaultCursorStepIndex(game) {
  if (game.steps[2]?.text === "swap") { return 2 }
  return game.steps[1]?.kind === "move" ? 1 : 0
}

function setCurrentGame(gameIndex, { updateHash = true, stepIndex = null } = {}) {
  const requestedGame = state.gamesByIndex.get(Number(gameIndex))
  const game = requestedGame || state.games[0]
  if (!game) { return }
  state.currentGameIndex = game.game_index
  state.currentStepIndex = requestedGame && stepIndex !== null
    ? normalizeStepIndex(game, stepIndex)
    : defaultCursorStepIndex(game)
  if (updateHash) { setHashState() }
  render()
}

function playedSideForPly(ply) { return ply % 2 === 1 ? "red" : "blue" }

function buildGame({ plies, final, ...game }) {
  const steps = []
  const graphPoints = []
  let line = ""
  let stream = ""

  for (let index = 0; index <= plies.length; index += 1) {
    const previous = plies[index - 1]
    const entry = plies[index] ?? final
    const played = entry?.played
    const node = {
      side: entry?.side || playedSideForPly(index + 1),
      played,
      candidates: entry?.analyze?.moves || [],
    }
    steps.push({
      index, kind: previous ? "move" : "root", line, node,
      text: previous?.played || "", streamEnd: stream.length,
    })

    if (previous) {
      // Match points use the mover's evaluation. Batch points use the next position's best move.
      const evidence = game.kind === "match"
        ? previous.analyze?.moves.find((row) => row.move === previous.played)
        : entry?.analyze?.best
      if (typeof evidence?.red_winrate === "number") {
        graphPoints.push({ ply: index, line, move: previous.played, side: previous.side, winrate: evidence.red_winrate })
      }
    }
    if (played) {
      line += played
      stream += compactMove(played)
    }
  }

  const result = hexworldResultToken(game)
  if (result) {
    stream += result
    steps.push({
      index: steps.length, kind: "terminal", line, node: steps[steps.length - 1].node,
      text: "resign", streamEnd: stream.length,
    })
  }
  return { ...game, steps, graphPoints, stream }
}

class MatchBundleReader {
  constructor(buffer) {
    this.buffer = buffer
    this.view = new DataView(buffer)
    this.offset = 0
    this.decoder = new TextDecoder()
  }

  requireBytes(byteCount) {
    if (this.offset + byteCount > this.view.byteLength) { throw new Error("Match bundle ended unexpectedly") }
  }

  readUint8() {
    this.requireBytes(1)
    const value = this.view.getUint8(this.offset)
    this.offset += 1
    return value
  }

  readUint16() {
    this.requireBytes(2)
    const value = this.view.getUint16(this.offset, true)
    this.offset += 2
    return value
  }

  readVaruint() {
    let value = 0
    let shift = 0
    while (shift <= 49) {
      const byte = this.readUint8()
      value += (byte & 0x7f) * 2 ** shift
      if ((byte & 0x80) === 0) { return value }
      shift += 7
    }
    throw new Error("Match bundle varuint is too large")
  }

  readString() {
    const byteLength = this.readVaruint()
    this.requireBytes(byteLength)
    const bytes = new Uint8Array(this.buffer, this.offset, byteLength)
    this.offset += byteLength
    return this.decoder.decode(bytes)
  }
}

function decodeOptionalBundleMetric(rawValue) {
  if (rawValue !== PACKED_OPTIONAL_NULL && rawValue > 1000) { throw new Error("Unsupported match bundle metric") }
  return decodeOptionalThousandths(rawValue, PACKED_OPTIONAL_NULL)
}

function readRequiredFlag(reader) {
  const flag = reader.readUint8()
  if (flag !== 0 && flag !== 1) { throw new Error("Unsupported match bundle flag") }
  return flag === 1
}

function decodeAnalysis(reader, readMove) {
  const bestMove = readMove()
  const bestRedWinrate = decodeOptionalBundleMetric(reader.readUint16())
  const candidateCount = reader.readVaruint()
  const moves = []
  for (let idx = 0; idx < candidateCount; idx += 1) {
    const move = readMove()
    if (!move) { throw new Error("Match bundle candidate is missing a move") }
    const redWinrate = decodeOptionalBundleMetric(reader.readUint16())
    const prior = decodeOptionalBundleMetric(reader.readUint16())
    const visitsPayload = reader.readVaruint()
    const row = { move }
    if (typeof redWinrate === "number") { row.red_winrate = redWinrate }
    if (visitsPayload > 0) { row.visits = visitsPayload - 1 }
    if (typeof prior === "number") { row.prior = prior }
    moves.push(row)
  }
  const analysis = { moves }
  if (bestMove && typeof bestRedWinrate === "number") {
    analysis.best = { move: bestMove, red_winrate: bestRedWinrate }
  }
  return analysis
}

function decodeGameRecord(reader, gameIndex) {
  const boardSize = reader.readUint16()
  const moveNames = []
  function readMove() {
    const code = reader.readUint16()
    if (code === 0) { return "" }
    if (code === MOVE_PASS) { return "pass" }
    if (code === MOVE_SWAP) { return "swap" }
    if (code > boardSize * boardSize) { throw new Error("Unsupported match bundle move") }
    return moveNames[code] ??= cellIdToMove(code - 1, boardSize)
  }

  const kindCode = reader.readUint8()
  const resultCode = reader.readUint8()
  const kind = { 1: "batch", 2: "match" }[kindCode]
  const result = { 0: "", 1: "red_resigned", 2: "blue_resigned" }[resultCode]
  if (!kind || result === undefined) { throw new Error("Unsupported match bundle game header") }
  const record = {
    kind,
    board_size: boardSize,
    red: reader.readString(),
    blue: reader.readString(),
    opening: reader.readString(),
    result,
    url: reader.readString(),
    plies: [],
    game_index: gameIndex,
  }
  const plyCount = reader.readVaruint()
  for (let idx = 0; idx < plyCount; idx += 1) {
    const ply = idx + 1
    const played = readMove()
    if (!played) { throw new Error("Match bundle ply is missing a played move") }
    const row = { ply, side: playedSideForPly(ply), played }
    if (readRequiredFlag(reader)) { row.analyze = decodeAnalysis(reader, readMove) }
    record.plies.push(row)
  }
  if (readRequiredFlag(reader)) {
    record.final = { side: record.plies.length % 2 === 0 ? "red" : "blue", analyze: decodeAnalysis(reader, readMove) }
  }
  return record
}

function decodeMatchBundle(rawBuffer) {
  if (!(rawBuffer instanceof ArrayBuffer) || rawBuffer.byteLength < BUNDLE_HEADER_SIZE) {
    throw new Error("Unsupported match data format")
  }
  const view = new DataView(rawBuffer)
  if (readAsciiMagic(view, 0, 3) !== BUNDLE_MAGIC) { throw new Error("Unsupported match data format") }
  const reader = new MatchBundleReader(rawBuffer)
  reader.offset = BUNDLE_HEADER_SIZE
  const gameCount = view.getUint32(3, true)
  const games = []
  for (let idx = 0; idx < gameCount; idx += 1) { games.push(decodeGameRecord(reader, idx + 1)) }
  if (reader.offset !== rawBuffer.byteLength) { throw new Error("Match bundle size mismatch") }
  return games
}

function normalizeLoadedData(rawBuffer) {
  const games = decodeMatchBundle(rawBuffer).map(buildGame)
  return { games, gamesByIndex: new Map(games.map((game) => [game.game_index, game])) }
}

function gameResultText(game) {
  if (game.result === "red_resigned") { return "0-1" }
  if (game.result === "blue_resigned") { return "1-0" }
  return "?"
}

function hexworldResultToken(game) {
  if (game.result === "red_resigned") { return ":rb" }
  if (game.result === "blue_resigned") { return ":rw" }
  return ""
}

let displayedGame = null

function renderGameDetails(game) {
  const container = elements.moveList
  const index = state.currentStepIndex
  if (displayedGame?.game !== game) {
    renderPlayerNames(game)
    renderGameSelect()
    const parts = game.steps.slice(1).map((step) => ({
      text: step.text, isFuture: step.index > index, line: step.index,
    }))
    const syncList = renderMoveList({ container, parts, currentMoveCount: index, activateLine: setCursorStep })
    displayedGame = { game, syncList }
  } else { displayedGame.syncList(index) }
}

function renderMatchNav(game) {
  const nav = elements.matchNav
  const gamePrevBtn = elements.gamePrevBtn
  const gameNextBtn = elements.gameNextBtn
  if (!game) {
    nav.hidden = true
    moveNavigation.sync({ atStart: true, atEnd: true })
    setNavButtonDisabled(gamePrevBtn, true)
    setNavButtonDisabled(gameNextBtn, true)
    return
  }
  const lastStepIndex = Math.max(0, game.steps.length - 1)
  const currentIndex = Math.max(0, Math.min(Number(state.currentStepIndex) || 0, lastStepIndex))
  const gamePosition = game.game_index
  nav.hidden = false
  moveNavigation.sync({ atStart: currentIndex <= 0, atEnd: currentIndex >= lastStepIndex })
  setNavButtonDisabled(gamePrevBtn, gamePosition <= 1)
  setNavButtonDisabled(gameNextBtn, gamePosition >= state.games.length)
}

function renderPlayerNames(game) {
  const container = elements.playerNames
  if (!(container instanceof HTMLElement)) { return }
  container.replaceChildren()
  const red = String(game?.red || "").trim()
  const blue = String(game?.blue || "").trim()
  if (!red && !blue) {
    container.hidden = true
    return
  }
  container.hidden = false
  const players = [
    { label: "Red", labelClass: "match-player-label-red", name: red },
    { label: "Blue", labelClass: "match-player-label-blue", name: blue },
  ]
  players.forEach((player, index) => {
    if (index > 0) {
      const sep = document.createElement("span")
      sep.className = "match-player-sep"
      sep.textContent = " · "
      container.appendChild(sep)
    }
    const label = document.createElement("span")
    label.className = `match-player-label ${player.labelClass}`
    label.textContent = `${player.label} `
    container.appendChild(label)
    const name = document.createElement("span")
    name.className = "match-player-name"
    name.textContent = player.name || "?"
    container.appendChild(name)
  })
}

function renderExternalLinks(game) {
  const container = elements.externalLinks
  if (!(container instanceof HTMLElement)) { return }
  renderBoardLinks(container, currentHexWorldUrl(game))
  const gameUrl = String(game?.url || "").trim()
  if (gameUrl) {
    const separator = document.createElement("span")
    separator.textContent = " · "
    container.appendChild(separator)
    const link = document.createElement("a")
    link.href = gameUrl
    link.target = "_blank"
    link.rel = "noopener noreferrer"
    link.textContent = "Original game"
    container.appendChild(link)
  }
}

function renderGameSelect() {
  const current = currentGame()
  const select = elements.gameSelect
  if (!(select instanceof HTMLSelectElement)) { return }
  const currentValue = current ? String(current.game_index) : ""
  if (select.options.length !== state.games.length) {
    select.replaceChildren()
    for (const game of state.games) {
      const option = document.createElement("option")
      option.value = String(game.game_index)
      option.textContent = gameSelectText(game)
      select.appendChild(option)
    }
  }
  select.value = currentValue
}

function gameSelectText(game) {
  const opening = String(game.opening || "").trim()
  const red = String(game.red || "").trim()
  const blue = String(game.blue || "").trim()
  const result = gameResultText(game)
  if (red && blue && opening && result !== "?") {
    return `${game.game_index} · ${red} vs ${blue} · ${opening} · ${result}`
  }
  if (red && blue && opening) { return `${game.game_index} · ${red} vs ${blue} · ${opening}` }
  if (red && blue && result !== "?") { return `${game.game_index} · ${red} vs ${blue} · ${result}` }
  if (red && blue) { return `${game.game_index} · ${red} vs ${blue}` }
  return `Game ${game.game_index}`
}

function hideEvalGraphTooltip() {
  if (!(elements.evalGraphTooltip instanceof HTMLElement)) { return }
  elements.evalGraphTooltip.hidden = true
}

function showEvalGraphTooltip(event, game, point) {
  if (event.pointerType === "touch") {
    hideEvalGraphTooltip()
    return
  }
  if (graphPreviewPoint !== point) {
    graphPreviewLabel.textContent = evalGraphPointLabel(point)
    window.BoardGraphPreview.draw(graphPreviewSvg, {
      game: "hex",
      boardSize: game.board_size,
      board: materializeBoardState(parseMoves(point.line), game.board_size),
    })
    graphPreviewPoint = point
  }
  window.BoardGraphPreview.place(elements.evalGraphTooltip, event.clientX, event.clientY)
}

function evalGraphPointLabel(point) {
  const moveText = point.move
  const prefix = moveText ? `${point.ply}. ${moveText}` : `${point.ply}.`
  return `${prefix} · ${percentText(point.winrate)}`
}

let evalGraph = null

function renderEvalGraph(game) {
  const svg = elements.evalGraph
  if (!(svg instanceof SVGSVGElement)) { return }
  hideEvalGraphTooltip()
  const svgRect = svg.getBoundingClientRect()
  const width = Math.max(1, Math.round(svgRect.width || svg.clientWidth || 320))
  const height = Math.max(1, Math.round(svgRect.height || svg.clientHeight || 264))
  if (game !== evalGraph?.game || width !== evalGraph.width || height !== evalGraph.height) {
    evalGraph = { game, width, height, select: drawEvalGraph(svg, game, width, height) }
  }
  evalGraph.select(currentLine(game))
}

function setGraphDotActive(dot, active) {
  dot.setAttribute("r", active ? "4.5" : "3")
  dot.setAttribute("stroke", active ? "rgb(246, 241, 232)" : "none")
  dot.setAttribute("stroke-width", active ? "2" : "0")
}

function drawEvalGraph(svg, game, width, height) {
  svg.replaceChildren()
  const marginLeft = 34
  const marginRight = 12
  const marginTop = 16
  const marginBottom = 28
  const plotWidth = Math.max(1, width - marginLeft - marginRight)
  const plotHeight = Math.max(1, height - marginTop - marginBottom)
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`)

  const points = game.graphPoints
  const axisColor = "rgba(110, 89, 70, 0.72)"

  const background = createSvgNode("rect")
  background.setAttribute("x", "0")
  background.setAttribute("y", "0")
  background.setAttribute("width", String(width))
  background.setAttribute("height", String(height))
  background.setAttribute("fill", "transparent")
  background.setAttribute("stroke", "none")
  svg.appendChild(background)

  if (points.length === 0) {
    const emptyText = createSvgNode("text")
    emptyText.setAttribute("x", String(width / 2))
    emptyText.setAttribute("y", String(height / 2))
    emptyText.setAttribute("text-anchor", "middle")
    emptyText.setAttribute("dominant-baseline", "middle")
    emptyText.setAttribute("class", "eval-graph-label")
    emptyText.textContent = "No eval graph data"
    svg.appendChild(emptyText)
    return () => {}
  }

  const firstPly = 1
  const lastPly = points[points.length - 1].ply
  const xDenom = Math.max(1, lastPly - firstPly)

  function xForPly(ply) { return marginLeft + ((ply - firstPly) * plotWidth) / xDenom }

  function yForWinrate(value) { return marginTop + (1.0 - value) * plotHeight }

  const yTicks = [{ value: 1.0, label: "100" }, { value: 0.5, label: "50" }, { value: 0.0, label: "0" }]
  for (const tick of yTicks) {
    const y = yForWinrate(tick.value)
    const grid = createSvgNode("line")
    grid.setAttribute("x1", String(marginLeft))
    grid.setAttribute("x2", String(width - marginRight))
    grid.setAttribute("y1", String(y))
    grid.setAttribute("y2", String(y))
    grid.setAttribute("stroke", axisColor)
    grid.setAttribute("stroke-width", "1")
    svg.appendChild(grid)

    const label = createSvgNode("text")
    label.setAttribute("x", String(marginLeft - 6))
    label.setAttribute("y", String(y))
    label.setAttribute("text-anchor", "end")
    label.setAttribute("dominant-baseline", "middle")
    label.setAttribute("class", "eval-graph-axis-label")
    label.textContent = tick.label
    svg.appendChild(label)
  }

  const xAxis = createSvgNode("line")
  xAxis.setAttribute("x1", String(marginLeft))
  xAxis.setAttribute("x2", String(width - marginRight))
  xAxis.setAttribute("y1", String(height - marginBottom))
  xAxis.setAttribute("y2", String(height - marginBottom))
  xAxis.setAttribute("stroke", axisColor)
  xAxis.setAttribute("stroke-width", "1")
  svg.appendChild(xAxis)

  const tickPlies = [...new Set([firstPly, Math.round((firstPly + lastPly) / 2), lastPly])]
  for (const ply of tickPlies) {
    const x = xForPly(ply)
    const tick = createSvgNode("line")
    tick.setAttribute("x1", String(x))
    tick.setAttribute("x2", String(x))
    tick.setAttribute("y1", String(height - marginBottom))
    tick.setAttribute("y2", String(height - marginBottom + 4))
    tick.setAttribute("stroke", axisColor)
    tick.setAttribute("stroke-width", "1")
    svg.appendChild(tick)

    const label = createSvgNode("text")
    label.setAttribute("x", String(x))
    label.setAttribute("y", String(height - marginBottom + 14))
    label.setAttribute("text-anchor", "middle")
    label.setAttribute("class", "eval-graph-axis-label")
    label.textContent = String(ply)
    svg.appendChild(label)
  }

  const series = [
    { key: "red", color: rgbText(RED_RGB), points: points.filter((point) => point.side === "red") },
    { key: "blue", color: rgbText(BLUE_RGB), points: points.filter((point) => point.side === "blue") },
  ]

  const cursorAnchor = svg.lastChild
  const cursor = createSvgNode("line")
  cursor.setAttribute("y1", String(marginTop))
  cursor.setAttribute("y2", String(height - marginBottom))
  cursor.setAttribute("stroke", axisColor)
  cursor.setAttribute("stroke-width", "1")
  cursor.setAttribute("stroke-dasharray", "3 4")
  const dots = new Map()

  for (const seriesRow of series) {
    if (seriesRow.points.length === 0) { continue }
    const polyline = createSvgNode("polyline")
    polyline.setAttribute(
      "points",
      seriesRow.points.map((point) => `${xForPly(point.ply)},${yForWinrate(point.winrate)}`).join(" "),
    )
    polyline.setAttribute("fill", "none")
    polyline.setAttribute("stroke", seriesRow.color)
    polyline.setAttribute("stroke-width", "2.5")
    polyline.setAttribute("stroke-linecap", "round")
    polyline.setAttribute("stroke-linejoin", "round")
    svg.appendChild(polyline)
  }

  for (const point of points) {
    const x = xForPly(point.ply)
    const y = yForWinrate(point.winrate)
    const color = point.side === "blue" ? rgbText(BLUE_RGB) : rgbText(RED_RGB)

    const dot = createSvgNode("circle")
    dot.setAttribute("cx", String(x))
    dot.setAttribute("cy", String(y))
    dot.setAttribute("fill", color)
    setGraphDotActive(dot, false)
    dots.set(point.line, dot)
    svg.appendChild(dot)

    const hit = createSvgNode("circle")
    hit.setAttribute("cx", String(x))
    hit.setAttribute("cy", String(y))
    hit.setAttribute("r", "9")
    hit.setAttribute("fill", "transparent")
    hit.setAttribute("class", "eval-graph-hit")
    hit.addEventListener("pointerenter", (event) => { showEvalGraphTooltip(event, game, point) })
    hit.addEventListener("pointermove", (event) => { showEvalGraphTooltip(event, game, point) })
    hit.addEventListener("pointerleave", () => { hideEvalGraphTooltip() })
    hit.addEventListener("pointercancel", hideEvalGraphTooltip)
    hit.addEventListener("click", () => { setCursorStep(point.ply) })
    svg.appendChild(hit)
  }

  let selected = null
  return (line) => {
    const dot = dots.get(line) || null
    if (selected === dot) { return }
    if (selected) { setGraphDotActive(selected, false) }
    selected = dot
    if (!dot) {
      cursor.remove()
      return
    }
    setGraphDotActive(dot, true)
    const x = dot.getAttribute("cx")
    cursor.setAttribute("x1", x)
    cursor.setAttribute("x2", x)
    if (!cursor.parentNode) { cursorAnchor.after(cursor) }
  }
}

window.addEventListener("blur", hideEvalGraphTooltip)
window.addEventListener("scroll", hideEvalGraphTooltip, true)

function renderBoard(game, node) {
  let topVisits = 0
  for (const candidate of node.candidates) {
    if (typeof candidate.visits === "number") { topVisits = Math.max(topVisits, candidate.visits) }
  }
  const overlays = new Map()
  for (const candidate of node.candidates) {
    overlays.set(candidate.move, {
      fill: overlayFill(candidate, node.side, topVisits),
      primaryText: percentText(overlayValue(candidate, node.side)),
      secondaryText: overlayVisits(candidate),
    })
  }
  const board = renderMoveTreeBoard({
    boardSvg,
    showCoords: state.showCoords,
    boardSize: game.board_size,
    currentLine: currentLine(game),
    extraViewBoxPoints: [swapControlPoint(game.board_size)],
    overlays,
    priorMode: state.overlayTextMode === "prior",
    played: { move: node.played, onClick: goNext },
    onActivateLastStone: goPrevious,
  })
  renderSideActionCandidateHex(node, board, topVisits)
  return board
}

function renderSideActionCandidateHex(node, board, topVisits) {
  const actions = ["pass", "swap"]
  const action = actions.includes(node.played)
    ? node.played
    : actions.find((move) => node.candidates.some((row) => row.move === move))
  if (!action) { return }
  const candidate = node.candidates.find((row) => row.move === action)
  const playedAction = node.played === action
  renderSideActionHex({
    boardSvg,
    point: swapControlPoint(currentGame().board_size),
    toPlay: board.toPlay,
    labelText: action === "pass" ? "Pass" : "Swap",
    title: action,
    onClick: playedAction ? goNext : null,
    fill: overlayFill(candidate, node.side, topVisits),
    primaryText: percentText(overlayValue(candidate, node.side)),
    secondaryText: overlayVisits(candidate),
    highlight: playedAction,
  })
}

function pasteMatchPosition(text) {
  const matchHash = text.includes("#") ? pastedPosition(text, /(?:^|\/)matches\.html(?:\?.*)?$/i) : null
  if (matchHash && !matchHash.includes(",")) {
    const { gameIndex, stepIndex } = parseHashState(matchHash)
    const game = state.gamesByIndex.get(gameIndex)
    if (!game || (stepIndex !== null && !game.steps[stepIndex])) { return false }
    setCurrentGame(gameIndex, { stepIndex })
    return true
  }

  const position = pastedHexPosition(text)
  if (!position) { return false }
  const { valid, boardSize, fullLine, cursor } = parseCompactCursorHash(position)
  if (!valid) { return false }
  // The Hex position parser ignores results, but resignation has its own match step.
  const [, past = "", future = ""] = position.split(",")
  const result = (past + future).trim().match(/:r[wb]$/)?.[0]
  const stepIndex = result && past.trim().endsWith(result) ? cursor + 1 : cursor
  const end = parseMoves(fullLine).length
  function matches(game) {
    if (game.board_size !== boardSize || game.steps[end]?.line !== fullLine) { return false }
    return !result || (game.steps[end + 1]?.kind === "terminal" && hexworldResultToken(game) === result)
  }
  const current = currentGame()
  if (current && matches(current)) { return setCursorStep(stepIndex) }
  const games = state.games.filter(matches)
  if (games.length !== 1) { return false }
  setCurrentGame(games[0].game_index, { stepIndex })
  return true
}

function matchPositionWithCursor(game, base) {
  const end = currentStep(game).streamEnd
  return hexWorldUrlWithCursor(base, game.stream.slice(0, end), game.stream.slice(end))
}

function currentHexWorldUrl(game) {
  return matchPositionWithCursor(game, `https://hexworld.org/board/#${game.board_size}nc1`)
}

function render() {
  const game = currentGame()
  if (!game) {
    setTurnStatus(elements.status, null)
    elements.status.textContent = state.dataError ? `Data load failed: ${state.dataError}` : "Loading match data..."
    if (elements.playerNames instanceof HTMLElement) {
      elements.playerNames.replaceChildren()
      elements.playerNames.hidden = true
    }
    displayedGame = null
    elements.moveList.replaceChildren()
    renderMatchNav(null)
    elements.shortcutHint.hidden = true
    elements.externalLinks.replaceChildren()
    overlayModeControls.sync()
    boardSvg.clear()
    evalGraph = null
    if (elements.evalGraph instanceof SVGSVGElement) { elements.evalGraph.replaceChildren() }
    hideEvalGraphTooltip()
    return
  }

  const node = currentNode(game)
  const board = renderBoard(game, node)
  setTurnStatus(elements.status, board.toPlay)
  renderGameDetails(game)
  renderMatchNav(game)
  elements.shortcutHint.hidden = false
  renderExternalLinks(game)
  renderEvalGraph(game)
  overlayModeControls.sync()
}

async function loadData() {
  if (state.games.length > 0) { return { games: state.games, gamesByIndex: state.gamesByIndex } }
  if (state.loadingPromise) { return state.loadingPromise }
  state.dataError = null
  render()
  state.loadingPromise = (async () => {
    const { games, gamesByIndex } = normalizeLoadedData(await fetchStudyBundle("./data/matches.bin.gz"))
    if (games.length === 0) { throw new Error("No games found in match data") }
    state.games = games
    state.gamesByIndex = gamesByIndex
    syncFromLocationHash()
    return { games, gamesByIndex }
  })()
    .catch((error) => {
      state.dataError = String(error instanceof Error ? error.message : error)
      render()
    })
    .finally(() => { state.loadingPromise = null })
  return state.loadingPromise
}

function stepGame(delta) {
  const game = currentGame()
  if (!game) { return }
  const idx = game.game_index - 1
  const next = state.games[idx + delta]
  if (!next) { return }
  setCurrentGame(next.game_index)
}

function toggleSwap() {
  const moves = parseMoves(currentLine())
  if (moves.length === 2 && moves[1] === "swap") { goPrevious() }
  else if (currentNode()?.played === "swap") { goNext() }
}

function syncFromLocationHash() {
  if (state.games.length === 0) { return }
  const parsed = parseHashState(decodeLocationHash())
  if (!parsed.valid) {
    replaceHash("")
    setCurrentGame(state.games[0].game_index, { updateHash: false })
    return
  }
  setCurrentGame(parsed.gameIndex || state.games[0].game_index, {
    updateHash: parsed.hasHash,
    stepIndex: parsed.stepIndex,
  })
}

function installEvalGraphResizeObserver() {
  if (!(elements.evalGraphWrap instanceof HTMLElement) || typeof ResizeObserver !== "function") { return }
  let lastSize = ""
  const observer = new ResizeObserver((entries) => {
    const rect = entries[0]?.contentRect
    if (!rect) { return }
    const nextSize = `${Math.round(rect.width)}x${Math.round(rect.height)}`
    if (nextSize === lastSize) { return }
    lastSize = nextSize
    const game = currentGame()
    if (game) { renderEvalGraph(game) }
  })
  observer.observe(elements.evalGraphWrap)
}

const moveNavigation = installMoveNavigation({
  container: elements.matchNav,
  goFirst,
  goPrevious,
  goNext,
  goLast,
})
elements.gamePrevBtn.addEventListener("click", () => {
  if (navButtonDisabled(elements.gamePrevBtn)) { return }
  stepGame(-1)
})
elements.gameNextBtn.addEventListener("click", () => {
  if (navButtonDisabled(elements.gameNextBtn)) { return }
  stepGame(1)
})
elements.gameSelect.addEventListener("change", (event) => {
  const next = Number(event.target.value)
  if (Number.isInteger(next) && next > 0) { setCurrentGame(next) }
})
elements.gameSelect.addEventListener("keydown", (event) => {
  if (shouldIgnoreGlobalKeydown(event) || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) { return }
  event.preventDefault()
  stepGame(event.key === "ArrowUp" ? -1 : 1)
})
elements.viewWinrateBtn.addEventListener("click", () => { overlayModeControls.set("winrate") })
elements.viewPriorBtn.addEventListener("click", () => { overlayModeControls.set("prior") })
window.addEventListener("hashchange", () => { syncFromLocationHash() })
installPositionClipboard({
  copy() {
    const game = currentGame()
    return game ? matchPositionWithCursor(game, game.board_size) : ""
  },
  paste: pasteMatchPosition,
})
installBoardShortcuts(state, () => {
  const game = currentGame()
  if (game) { renderBoard(game, currentNode(game)) }
}, {
  toggleSwap,
  toggleOverlayMode: overlayModeControls.toggle,
  goPrevious, goNext, goFirst, goLast,
})

installSelectorTaps()
installEvalGraphResizeObserver()
void loadData()
