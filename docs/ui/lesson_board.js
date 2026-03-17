(() => {
  const HEX_SIZE = 24
  const CELL_SIZE = HEX_SIZE - 1.5
  const OUTLINE_WIDTH = 2.4
  const { analysisOverlayFill, createSvgTools, rgbText, THEME } = window.HexStudyUI
  const { renderBoardFrame, setupBoardViewBox } = window.HexMoveTree
  const { formatCell, materializeBoardState, parseCell, pointKey } = globalThis.HexPosition
  const { BLUE_RGB, GRID_EDGE, OFF_WHITE_RGB, RED_RGB } = THEME
  const stoneFill = { red: rgbText(RED_RGB), blue: rgbText(BLUE_RGB) }
  const outlineStroke = { red: "var(--red-text)", blue: "var(--blue-text)" }
  const emptyFill = rgbText(OFF_WHITE_RGB)

  function create({ svg, size, moves, evaluations = [] }) {
    function createLayer() {
      const layer = document.createElementNS(svg.namespaceURI, "g")
      svg.appendChild(layer)
      return createSvgTools({
        board: svg, layer, hexSize: HEX_SIZE, defaultFill: emptyFill,
        defaultStroke: GRID_EDGE, defaultStrokeWidth: 0.85,
      })
    }

    const cells = createLayer()
    const frame = createLayer()
    const outlines = createLayer()

    const board = materializeBoardState(moves, size)
    const topVisits = Math.max(1, ...evaluations.flat().map((evaluation) => evaluation?.[1] ?? 0))

    function renderBoard() {
      setupBoardViewBox(frame, size)
      frame.beginFrame()
      renderBoardFrame(frame, size)
      frame.endFrame()

      cells.beginFrame()
      for (let row = 1; row <= size; row += 1) {
        for (let col = 1; col <= size; col += 1) {
          const move = formatCell(col, row)
          const stone = board.occupied.get(pointKey(col, row))
          const evaluation = stone ? null : evaluations[row - 1]?.[col - 1]
          const [winrate, visits] = evaluation || []
          const rateText = evaluation ? winrate.toFixed(1) : ""
          const fill = stone ? stoneFill[stone.color] : analysisOverlayFill(
            evaluation && { winrate: winrate / 100, visits, topVisits },
            { emptyFill },
          )
          // Full-size hit areas meet in the gaps between the inset faces.
          cells.appendHex(col, row, {
            size: HEX_SIZE, fill: "transparent", stroke: "none", className: "board-hover-hit", title: move,
            attributes: { "data-lesson-cell": move, "data-lesson-cell-color": stone?.color ?? board.toPlay },
          })
          const { cx, cy } = cells.appendHex(col, row, {
            size: CELL_SIZE, fill, stroke: stone ? "none" : GRID_EDGE, className: "board-hex board-hex-face",
          })
          if (evaluation) cells.appendStackedText(cx, cy, rateText, String(visits))
          if (stone?.isLast) cells.appendCircle(cx, cy, 3.4, { className: "last-move-dot" })
        }
      }
      cells.endFrame()
    }

    function highlight(references) {
      const cellsByMove = new Map()
      for (const { move, color } of references) {
        if (!cellsByMove.has(move)) cellsByMove.set(move, new Set())
        cellsByMove.get(move).add(color)
      }

      outlines.beginFrame()
      for (const [move, colors] of cellsByMove) {
        const point = parseCell(move)
        const occupied = board.occupied.has(pointKey(point.col, point.row))
        let radius = CELL_SIZE
        for (const color of colors) {
          const ring = { size: radius, fill: "none", attributes: { "pointer-events": "none", "stroke-linejoin": "round" } }
          if (occupied) {
            outlines.appendHex(point, {
              ...ring, className: "lesson-board-outline-halo", stroke: emptyFill, strokeWidth: OUTLINE_WIDTH + 1.6,
            })
          }
          outlines.appendHex(point, {
            ...ring,
            className: "lesson-board-outline",
            stroke: outlineStroke[color] || "var(--ink)",
            strokeWidth: OUTLINE_WIDTH,
          })
          radius -= 5
        }
      }
      outlines.endFrame()
    }

    renderBoard()
    return { highlight, toPlay: board.toPlay }
  }

  window.HexLessonBoard = { create }
})()
