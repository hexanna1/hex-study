(() => {
  const HEX_SIZE = 24

  function create({ board: svg, getAnalysis, drawFrame, dragAboveFrame = false }) {
    const {
      analysisOverlayFill, createSvgTools, rgbText, stoneTextColor,
      THEME: { BLUE_RGB, GRID_EDGE, OFF_WHITE_RGB, RED_RGB },
    } = window.HexStudyUI
    const { formatCell, pointKey } = globalThis.HexPosition
    const { applyBranchOutline, branchChildrenByKey } = window.HexBoardEditor
    const emptyFill = rgbText(OFF_WHITE_RGB)
    const stoneFill = { red: rgbText(RED_RGB), blue: rgbText(BLUE_RGB) }
    const faceClass = "board-hex board-hex-face"

    function createLayer() {
      const layer = document.createElementNS(svg.namespaceURI, "g")
      svg.appendChild(layer)
      return createSvgTools({
        board: svg,
        layer,
        hexSize: HEX_SIZE,
        defaultFill: emptyFill,
        defaultStroke: GRID_EDGE,
        defaultStrokeWidth: "0.85",
      })
    }
    const boardSvg = createLayer()
    const labels = createLayer()
    const frame = createLayer()
    const variation = createLayer()
    const faces = []
    let lastBoard = null, lastBranches = null, lastDragSource = null, framedSize = null

    function hitClass(stone) {
      if (!stone) return "board-hover-hit clickable hoverable"
      return stone.isLast ? "board-hover-hit clickable board-drag-hit" : "board-hover-hit board-drag-hit"
    }

    function buildFaces(cells) {
      faces.length = 0
      boardSvg.beginFrame()
      for (const { col, row } of cells) {
        const label = formatCell(col, row)
        const hit = boardSvg.appendHex(col, row, {
          fill: "transparent", stroke: "none", className: hitClass(null),
          size: HEX_SIZE, title: label, boardPoint: true,
        })
        const { cx, cy, polygon } = boardSvg.appendHex(col, row, { className: faceClass })
        faces.push({
          cx, cy, polygon, key: pointKey(col, row), label, hit: hit.polygon,
          stone: null, branch: false, fill: emptyFill, painted: emptyFill,
        })
      }
      boardSvg.endFrame()
    }

    // Hit geometry stays fixed between size and orientation changes.
    function updateFaces(board, branchChildren, dragSourceKey) {
      const branches = branchChildrenByKey(branchChildren, board.occupied)
      for (const face of faces) {
        const { key, polygon } = face
        const stone = board.occupied.get(key) || null
        if (stone !== face.stone) {
          if (!stone || !face.stone) polygon.setAttribute("stroke", stone ? "none" : GRID_EDGE)
          const hit = hitClass(stone)
          if (hit !== hitClass(face.stone)) face.hit.setAttribute("class", hit)
          face.fill = stone ? stoneFill[stone.color] : emptyFill
          face.stone = stone
        }
        const branch = branches.get(key)
        if (branch || face.branch || key === dragSourceKey || key === lastDragSource) {
          polygon.setAttribute("class", key === dragSourceKey ? faceClass + " drag-source" : faceClass)
          // Branch outlines set inline stroke and hover colors.
          if (face.branch) polygon.removeAttribute("style")
          if (branch) applyBranchOutline(polygon, branch, board.toPlay)
          face.branch = Boolean(branch)
        }
      }
    }

    function renderBoard({ analysisByKey, board, cells, branchChildren, display, position, previewOnly }) {
      const analysis = getAnalysis()
      if (previewOnly && !display.drag) {
        variation.beginFrame()
        analysis?.renderPv(variation, board.toPlay, display)
        variation.endFrame()
        return
      }
      if (boardSvg.setBoardOrientation(display.boardOrientation)) {
        labels.setBoardOrientation(display.boardOrientation)
        frame.setBoardOrientation(display.boardOrientation)
        variation.setBoardOrientation(display.boardOrientation)
        framedSize = null
      }
      if (framedSize !== position.boardSize) {
        framedSize = position.boardSize
        frame.beginFrame()
        drawFrame(frame, framedSize, cells)
        frame.endFrame()
        buildFaces(cells)
        lastBoard = null
      }
      const overlayMode = analysis?.overlayMode() || "winrate"
      const dragActive = Boolean(display.drag)
      svg.classList.toggle("dragging", dragActive)
      const dragSourceKey = dragActive ? pointKey(display.drag.startPoint.col, display.drag.startPoint.row) : null
      if (board !== lastBoard || branchChildren !== lastBranches || dragSourceKey !== lastDragSource) {
        updateFaces(board, branchChildren, dragSourceKey)
        lastBoard = board
        lastBranches = branchChildren
        lastDragSource = dragSourceKey
      }
      labels.beginFrame()
      variation.beginFrame()
      for (const face of faces) {
        const { cx, cy, polygon, key, stone, label, fill } = face
        const overlay = stone ? null : analysisByKey.get(key)
        const faceFill = overlay ? analysisOverlayFill(overlay, { mode: overlayMode }) || fill : fill
        if (face.painted !== faceFill) {
          polygon.setAttribute("fill", faceFill)
          face.painted = faceFill
        }
        if (display.showCoords) {
          labels.appendText(cx, cy, label, "cell-text", stone ? stoneTextColor(stone) : null)
        } else if (overlay) {
          const { primary, secondary } = window.BoardAnalysis.overlayText(overlay, overlayMode)
          if (primary && secondary) labels.appendStackedText(cx, cy, primary, secondary)
          else if (primary || secondary) labels.appendText(cx, cy, primary || secondary)
        } else if (stone && display.showMoveNumbers) {
          labels.appendText(cx, cy, stone.ply, "cell-text", stoneTextColor(stone))
        } else if (stone?.isLast) {
          labels.appendCircle(cx, cy, Math.max(2, HEX_SIZE * 0.14), {
            className: "last-move-dot",
            fill: emptyFill,
          })
        }
      }
      if (dragActive && display.drag.targetPoint) {
        const ghostFill = stoneFill[display.drag.sourceColor]
        const overlay = dragAboveFrame ? variation : labels
        overlay.appendHex(display.drag.targetPoint.col, display.drag.targetPoint.row, {
          fill: ghostFill,
          stroke: "none",
          className: "board-ghost",
        })
      }
      labels.endFrame()
      if (!dragActive) analysis?.renderPv(variation, board.toPlay, display)
      variation.endFrame()
    }

    return renderBoard
  }
  window.AnalysisBoardRenderer = { create }
})()
