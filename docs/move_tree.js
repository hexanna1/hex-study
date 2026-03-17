(() => {
  const HEX_SIZE = 24
  const VIEW_PADDING = 34
  const COORD_VIEW_PADDING = 8

  const {
    createSvgTools,
    rgbText,
    stoneTextColor,
    turnRgbaText,
    THEME,
  } = window.HexStudyUI
  const { BLUE_RGB, GRID_EDGE, OFF_WHITE_RGB, RED_RGB } = THEME
  const {
    alphaLabel,
    formatCell,
    materializeBoardState,
    parseMoves,
    pointKey,
  } = globalThis.HexPosition

  function numberText(value) { return Number(value).toFixed(1) }

  function swapControlPoint(boardSize) {
    const size = Number(boardSize || 11)
    return { col: -2, row: Math.round(1 + (2 * (size - 1)) / 3) }
  }

  function createBoardSvg(board, layer = board) {
    const tools = createSvgTools({
      board,
      layer,
      hexSize: HEX_SIZE,
      defaultFill: rgbText(OFF_WHITE_RGB),
      defaultStroke: GRID_EDGE,
      defaultStrokeWidth: "0.85",
    })
    let viewBoxKey = null

    function setBoardOrientation(orientation) {
      if (tools.setBoardOrientation(orientation)) viewBoxKey = null
    }

    function setupViewBox(boardSize, extraPoints = null, rows = boardSize) {
      const key = `${boardSize}:${rows}:${(extraPoints || []).map((point) => `${point.col},${point.row}`).join(";")}`
      if (key === viewBoxKey) return
      viewBoxKey = key
      setupBoardViewBox(tools, boardSize, extraPoints, rows)
    }

    return { ...tools, setupViewBox, setBoardOrientation, renderFrame: (size, rows) => renderBoardFrame(tools, size, rows) }
  }

  function setupBoardViewBox(tools, boardSize, extraPoints = null, rows = boardSize) {
    const boardPoints = []
    for (let row = 1; row <= rows; row += 1) {
      for (let col = 1; col <= boardSize; col += 1) { boardPoints.push({ col, row }) }
    }
    const coordPoints = []
    for (let row = 1; row <= rows; row += 1) { coordPoints.push({ col: 0, row }) }
    for (let col = 1; col <= boardSize; col += 1) { coordPoints.push({ col, row: 0 }) }
    tools.setViewBoxFromPoints({
      boardPoints,
      coordPoints,
      extraPoints,
      viewPadding: VIEW_PADDING,
      coordViewPadding: COORD_VIEW_PADDING,
    })
  }

  function renderBoardFrame(tools, boardSize, rows = boardSize) {
    const borderRed = rgbText(RED_RGB)
    const borderBlue = rgbText(BLUE_RGB)
    const borderWidth = 4

    for (let col = 1; col <= boardSize; col += 1) {
      let cx
      let cy ;[cx, cy] = tools.pointToPixel(col, 1)
      let a = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 4)
      let b = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 5)
      let c = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 0)
      tools.appendLine(a[0], a[1], b[0], b[1], borderRed, borderWidth)
      tools.appendLine(b[0], b[1], c[0], c[1], borderRed, borderWidth)
      ;[cx, cy] = tools.pointToPixel(col, rows)
      a = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 3)
      b = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 2)
      c = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 1)
      tools.appendLine(a[0], a[1], b[0], b[1], borderRed, borderWidth)
      tools.appendLine(b[0], b[1], c[0], c[1], borderRed, borderWidth)
    }

    for (let row = 1; row <= rows; row += 1) {
      let cx
      let cy ;[cx, cy] = tools.pointToPixel(1, row)
      let a = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 2)
      let b = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 3)
      let c = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 4)
      tools.appendLine(a[0], a[1], b[0], b[1], borderBlue, borderWidth)
      tools.appendLine(b[0], b[1], c[0], c[1], borderBlue, borderWidth)
      ;[cx, cy] = tools.pointToPixel(boardSize, row)
      a = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 5)
      b = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 0)
      c = tools.hexCorner(cx, cy, HEX_SIZE - 1.5, 1)
      tools.appendLine(a[0], a[1], b[0], b[1], borderBlue, borderWidth)
      tools.appendLine(b[0], b[1], c[0], c[1], borderBlue, borderWidth)
    }

    for (let col = 1; col <= boardSize; col += 1) {
      const [cx, cy] = tools.pointToPixel(col, 0)
      tools.appendText(cx, cy, alphaLabel(col), "coord-text")
    }
    for (let row = 1; row <= rows; row += 1) {
      const [cx, cy] = tools.pointToPixel(0, row)
      tools.appendText(cx, cy, String(row), "coord-text")
    }
  }

  function renderSideActionHex({
    boardSvg,
    point,
    toPlay,
    labelText = "",
    title = "",
    onClick = null,
    fill = rgbText(OFF_WHITE_RGB),
    stroke = GRID_EDGE,
    strokeWidth = "0.85",
    className = "board-hex side-action board-hex-face",
    primaryText = "",
    secondaryText = "",
    primaryTextClass = "cell-text",
    secondaryTextClass = "cell-stack-text",
    primaryTextFill = null,
    highlight = false,
  }) {
    if (!boardSvg || !point) { return null }
    const hoverColor = toPlay === "red" ? rgbText(RED_RGB) : rgbText(BLUE_RGB)
    const hoverFill = turnRgbaText(toPlay, 0.12)
    const hitClasses = ["board-hover-hit"]
    if (typeof onClick === "function") { hitClasses.push("clickable", "hoverable") }
    const hoverHex = boardSvg.appendHex(point.col, point.row, {
      fill: "transparent",
      stroke: "none",
      className: hitClasses.join(" "),
      title,
      onClick,
      size: HEX_SIZE,
    })
    hoverHex.polygon.style.setProperty("--hover-fill", hoverFill)
    const hex = boardSvg.appendHex(point.col, point.row, {
      fill,
      stroke: highlight ? hoverColor : stroke,
      strokeWidth: highlight ? "1.6" : strokeWidth,
      className,
      title,
      onClick,
    })
    if (highlight) { hex.polygon.style.strokeWidth = "1.6" }
    hex.polygon.style.setProperty("--hover-outline", hoverColor)
    if (primaryText && secondaryText) {
      boardSvg.appendStackedText(hex.cx, hex.cy, primaryText, secondaryText, primaryTextClass, secondaryTextClass)
    } else if (primaryText || secondaryText) {
      boardSvg.appendText(hex.cx, hex.cy, primaryText || secondaryText, primaryTextClass, primaryTextFill)
    }
    if (labelText) { boardSvg.appendText(hex.cx, hex.cy - HEX_SIZE * 1.28, labelText, "side-action-label") }
    return hex
  }

  function renderMoveTreeBoard({
    boardSvg,
    boardSize,
    currentLine,
    showCoords,
    overlays,
    priorMode,
    onActivateLastStone,
    draggable = false,
    extraViewBoxPoints = null,
    candidateStroke = "none",
    nextMove = null,
    played = null,
  }) {
    const board = materializeBoardState(parseMoves(currentLine), boardSize)
    const candidateClass = "board-hex candidate board-hex-face" + (priorMode ? " candidate-prior" : "")
    const hoverColor = board.toPlay === "red" ? rgbText(RED_RGB) : rgbText(BLUE_RGB)
    boardSvg.beginFrame({ cacheShapes: true })
    boardSvg.setupViewBox(boardSize, extraViewBoxPoints)
    boardSvg.setHoverTurn(board.toPlay)
    for (let row = 1; row <= boardSize; row += 1) {
      for (let col = 1; col <= boardSize; col += 1) {
        const move = formatCell(col, row)
        const stone = board.occupied.get(pointKey(col, row))
        const overlay = overlays.get(move)
        const isPlayed = played?.move === move
        const onClick = stone?.isLast ? onActivateLastStone : isPlayed ? played.onClick : overlay?.onClick
        let hitClass = "board-hover-hit"
        if (draggable && stone) hitClass += " board-drag-hit"
        if (onClick) { hitClass += overlay && !stone ? " clickable hoverable" : " clickable" }
        boardSvg.appendHex(col, row, {
          fill: "transparent",
          stroke: "none",
          className: hitClass,
          size: HEX_SIZE,
          title: move,
          boardPoint: true,
          attributes: draggable && stone ? { "data-ply": stone.ply === "S" ? 1 : stone.ply } : null,
          onClick,
        })
        const hex = boardSvg.appendHex(col, row, {
          nextMove: move === nextMove,
          fill: stone ? rgbText(stone.color === "red" ? RED_RGB : BLUE_RGB) : overlay?.fill,
          stroke: stone ? "none" : overlay ? candidateStroke : GRID_EDGE,
          className: overlay ? candidateClass : "board-hex board-hex-face",
          attributes: isPlayed
            ? { style: `stroke:${hoverColor};stroke-width:1.6;--hover-outline:${hoverColor}` }
            : null,
        })

        if (showCoords || stone) {
          const label = showCoords ? move : String(stone.ply)
          boardSvg.appendText(hex.cx, hex.cy, label, "cell-text", stone ? stoneTextColor(stone) : null)
        } else if (overlay) {
          const { primaryText, secondaryText } = overlay
          if (primaryText && secondaryText) {
            boardSvg.appendStackedText(hex.cx, hex.cy, primaryText, secondaryText)
          } else if (primaryText || secondaryText) { boardSvg.appendText(hex.cx, hex.cy, primaryText || secondaryText) }
        }
      }
    }
    boardSvg.renderFrame(boardSize)
    boardSvg.endFrame()
    return board
  }

  window.HexMoveTree = {
    createBoardSvg,
    numberText,
    renderBoardFrame,
    renderMoveTreeBoard,
    renderSideActionHex,
    setupBoardViewBox,
    swapControlPoint,
  }
})()
