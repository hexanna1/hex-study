(() => {
  const SVG_NS = "http://www.w3.org/2000/svg"
  const COPY_FEEDBACK_MS = 1200
  const STACK_TEXT_GAP_PX = -2
  const HOLD_REPEAT_INTERVAL_NUMERATOR_MS = 200
  const SELECTOR_TAP_MOVEMENT_PX = 10
  const SQRT3 = Math.sqrt(3)
  const copyFeedbackTimers = new WeakMap()
  const holdButtons = new WeakSet()
  const BYTE_POPCOUNTS = Uint8Array.from({ length: 256 }, (_, value) => {
    let count = 0
    for (; value; value &= value - 1) count += 1
    return count
  })
  const THEME = {
    ANALYSIS_BEST_RGB: [175, 235, 240],
    BLUE_RGB: [40, 100, 220],
    CANDIDATE_HIGH: [170, 125, 210],
    CANDIDATE_LOW: [244, 232, 250],
    DRAW_RGB: [0, 158, 115],
    DRAW_LOW: [229, 245, 241],
    GRID_EDGE: "rgb(182, 182, 182)",
    OFF_WHITE_RGB: [246, 241, 232],
    RED_RGB: [220, 60, 60],
    TEXT_ON_DARK_RGB: [250, 250, 250],
  }

  function clamp01(value) { return Math.max(0, Math.min(1, Number(value))) }

  function lerpRgb(a, b, t) {
    const tt = clamp01(t)
    return a.map((value, index) => Math.round(value + (b[index] - value) * tt))
  }

  function rgbText(rgb) { return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})` }

  function rgbaText(rgb, alpha) { return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})` }

  function turnRgb(toPlay) { return toPlay === "red" ? THEME.RED_RGB : THEME.BLUE_RGB }

  function turnRgbaText(toPlay, alpha) { return rgbaText(turnRgb(toPlay), alpha) }

  function stoneTextColor(stone) {
    const base = stone?.color === "red" ? THEME.RED_RGB : THEME.BLUE_RGB
    return rgbText(stone?.isLast ? THEME.TEXT_ON_DARK_RGB : lerpRgb(base, THEME.TEXT_ON_DARK_RGB, 0.45))
  }

  function radians(degrees) { return (degrees * Math.PI) / 180 }

  function createBoardProjection({ cornerDegrees, pointToPixel }) {
    const corners = cornerDegrees.map((degrees) => {
      const angle = radians(degrees)
      return [Math.cos(angle), Math.sin(angle)]
    })
    return {
      pointToPixel,
      hexCorner(cx, cy, size, index) {
        const [dx, dy] = corners[index % corners.length]
        return [cx + size * dx, cy + size * dy]
      },
      hexPolygonPoints(cx, cy, size) {
        const points = []
        for (const [dx, dy] of corners) { points.push(`${cx + size * dx},${cy + size * dy}`) }
        return points.join(" ")
      },
    }
  }

  const BOARD_PROJECTIONS = {
    flat: createBoardProjection({
      cornerDegrees: [-30, 30, 90, 150, 210, 270],
      pointToPixel: (hexSize, col, row) => [hexSize * SQRT3 * (col + row / 2), hexSize * 1.5 * row],
    }),
    diamond: createBoardProjection({
      cornerDegrees: [-60, 0, 60, 120, 180, 240],
      pointToPixel: (hexSize, col, row) => [hexSize * 1.5 * (col + row), hexSize * (SQRT3 / 2) * (row - col)],
    }),
  }

  function boardProjectionForOrientation(orientation) {
    return orientation === "diamond" ? BOARD_PROJECTIONS.diamond : BOARD_PROJECTIONS.flat
  }

  function decodeThousandths(raw) {
    if (typeof raw !== "number") { return null }
    return Number(raw) / 1000
  }

  function decodeOptionalThousandths(raw, nullSentinel = 1023) {
    return raw === nullSentinel ? null : decodeThousandths(raw)
  }

  function formatVisits(value) {
    if (value === null || value === undefined) { return "" }
    const v = Number(value)
    if (!Number.isFinite(v)) { return "" }
    if (v < 1000) { return String(Math.trunc(v)) }
    if (v < 100000) { return `${(v / 1000).toFixed(1)}k` }
    if (v < 1000000) { return `${Math.trunc(v / 1000)}k` }
    if (v < 10000000) { return `${(v / 1000000).toFixed(2)}m` }
    if (v < 1000000000) { return `${(v / 1000000).toFixed(1)}m` }
    return `${(v / 1000000).toFixed(0)}m`
  }

  function formatSubtreeCount(count, symmetry = false) {
    return `${formatVisits(count)} node${count === 1 ? "" : "s"}${symmetry ? " (excl. symmetry)" : ""}`
  }

  function percentText(value) {
    return typeof value === "number" && Number.isFinite(value) ? (100 * value).toFixed(1) : ""
  }

  function hexWorldUrlWithCursor(base, pastStream = "", futureStream = "") {
    const past = String(pastStream || "")
    const future = String(futureStream || "")
    if (!future) { return past ? `${base},${past}` : String(base || "") }
    if (!past) { return `${base},,${future}` }
    return `${base},${past},${future}`
  }

  function decodeLocationHash() {
    if (!window.location.hash) { return "" }
    try { return decodeURIComponent(window.location.hash.slice(1)) } catch { return null }
  }

  function closeHashBlock(text, closing) {
    if (text.endsWith(`\\${closing}`)) { return `${text.slice(0, -2)}${closing}` }
    return text.endsWith(closing) ? text : `${text}${closing}`
  }

  async function fetchStudyBundle(url, signal) {
    const response = await fetch(url, { cache: "no-cache", signal })
    if (!response.ok) { throw new Error(`HTTP ${response.status}`) }
    const stream = response.body.pipeThrough(new DecompressionStream("gzip"))
    return new Response(stream).arrayBuffer()
  }

  function renderExternalLink(container, url, text) {
    if (!(container instanceof HTMLElement) || !String(url || "")) { return }
    const a = document.createElement("a")
    a.href = String(url)
    a.target = "_blank"
    a.rel = "noopener noreferrer"
    a.textContent = text
    container.appendChild(a)
  }

  function renderBoardLinks(container, hexWorldUrl) {
    if (!(container instanceof HTMLElement)) return
    container.replaceChildren()
    if (!hexWorldUrl) return
    const editorUrl = new URL("./hex.html", document.baseURI)
    editorUrl.hash = new URL(hexWorldUrl).hash
    renderExternalLink(container, editorUrl.href, "Hexata")
    container.append(document.createTextNode(" · "))
    renderExternalLink(container, hexWorldUrl, "HexWorld")
  }

  function safeFileStem(text, fallback = "board") {
    const stem = String(text || "") .trim() .toLowerCase() .replace(/[^a-z0-9]+/g, "-") .replace(/^-+|-+$/g, "")
    return stem || fallback
  }

  function applyExportSvgSize(svg) {
    if (svg.getAttribute("width") && svg.getAttribute("height")) { return }
    const parts = String(svg.getAttribute("viewBox") || "") .trim() .split(/\s+/) .map(Number)
    if (parts.length !== 4 || parts.some((part) => !Number.isFinite(part))) { return }
    svg.setAttribute("width", String(Math.ceil(parts[2])))
    svg.setAttribute("height", String(Math.ceil(parts[3])))
  }

  function exportSvgStyle(svg) {
    const fontFamily = (
      window.getComputedStyle(svg).fontFamily ||
      window.getComputedStyle(document.body).fontFamily ||
      "serif"
    ).replace(/;/g, "")
    const coordSample = svg.querySelector(".coord-text")
    const coordFill = coordSample ? window.getComputedStyle(coordSample).fill : "currentColor"
    const boardStyle = window.getComputedStyle(svg)
    const cellFontSize = boardStyle.getPropertyValue("--study-cell-font-size").trim() || "12px"
    const stackFontSize = boardStyle.getPropertyValue("--study-stack-font-size").trim() || "12px"
    const cellStrokeWidth = boardStyle.getPropertyValue("--study-cell-stroke-width").trim() || "0.75"
    const vectorEffect = svg.classList.contains("benty-board") ? "non-scaling-stroke" : "none"
    return `
      .board-hover-hit { display: none; }
      .board-hex {
        stroke-width: ${cellStrokeWidth};
        vector-effect: ${vectorEffect};
      }
      .board line { vector-effect: ${vectorEffect}; }
      .cell-text,
      .cell-stack-text {
        fill: #111111;
        font-family: ${fontFamily};
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .cell-text { font-size: ${cellFontSize}; }
      .cell-stack-text { font-size: ${stackFontSize}; }
      .coord-text {
        fill: ${coordFill};
        font-family: ${fontFamily};
        font-size: 13px;
        font-weight: 700;
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .board-pv-label {
        fill: rgb(250, 250, 250);
        font-family: ${fontFamily};
        font-size: ${cellFontSize};
        font-weight: 700;
        text-anchor: middle;
        dominant-baseline: middle;
      }
      .last-move-dot,
      .board-ghost {
        pointer-events: none;
      }
    `
  }

  function serializeBoardSvg(svg) {
    if (!svg || String(svg.tagName || "").toLowerCase() !== "svg") { return "" }
    const clone = svg.cloneNode(true)
    clone.setAttribute("xmlns", SVG_NS)
    clone.setAttribute("version", "1.1")
    applyExportSvgSize(clone)

    const style = document.createElementNS(SVG_NS, "style")
    style.textContent = exportSvgStyle(svg)
    clone.insertBefore(style, clone.firstChild)

    return `<?xml version="1.0" encoding="UTF-8"?>\n${new XMLSerializer().serializeToString(clone)}\n`
  }

  async function downloadBoardPng(svg, filename) {
    const svgUrl = URL.createObjectURL(new Blob([serializeBoardSvg(svg)], { type: "image/svg+xml;charset=utf-8" }))
    const image = new Image()
    try {
      await new Promise((resolve, reject) => {
        image.onload = resolve
        image.onerror = () => reject(new Error("Could not render board image."))
        image.src = svgUrl
      })
      const scale = 1600 / Math.max(image.naturalWidth, image.naturalHeight)
      const canvas = document.createElement("canvas")
      canvas.width = Math.round(image.naturalWidth * scale)
      canvas.height = Math.round(image.naturalHeight * scale)
      const context = canvas.getContext("2d")
      context.fillStyle = window.getComputedStyle(document.body).backgroundColor
      context.fillRect(0, 0, canvas.width, canvas.height)
      context.drawImage(image, 0, 0, canvas.width, canvas.height)
      const blob = await new Promise((resolve, reject) =>
        canvas.toBlob((result) => (result ? resolve(result) : reject(new Error("Could not create PNG."))), "image/png"),
      )
      downloadBlob(blob, filename)
    } finally { URL.revokeObjectURL(svgUrl) }
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob)
    const link = document.createElement("a")
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 0)
  }

  function replaceHash(hash = "") {
    const hashText = String(hash || "")
    const normalizedHash = hashText && !hashText.startsWith("#") ? `#${hashText}` : hashText
    const nextUrl = `${window.location.pathname}${normalizedHash}`
    const currentUrl = `${window.location.pathname}${window.location.search}${window.location.hash}`
    if (nextUrl !== currentUrl) { window.history.replaceState(null, "", nextUrl) }
  }

  function setTurnStatus(element, toPlay) {
    if (!(element instanceof HTMLElement)) { return }
    if (!(toPlay === "red" || toPlay === "blue")) {
      element.textContent = "Turn: —"
      element.className = "turn-indicator"
      return
    }
    element.textContent = `Turn: ${toPlay === "red" ? "Red" : "Blue"}`
    element.className = `turn-indicator ${toPlay === "red" ? "turn-red" : "turn-blue"}`
  }

  function copyButtonAriaLabel(button) {
    const action = button.dataset.copyAction || button.getAttribute("aria-label") || "Copy"
    button.dataset.copyAction = action
    const value = String(button.textContent || "").trim()
    return value ? `${action}: ${value}` : action
  }

  function setCopyButtonValue(button, value) {
    const content = button.querySelector(".copy-value")
    const text = String(value ?? "")
    if (content.textContent !== text) {
      window.clearTimeout(copyFeedbackTimers.get(button))
      copyFeedbackTimers.delete(button)
      button.dataset.copyLabel = "Copy"
    }
    content.textContent = text
    if (!copyFeedbackTimers.has(button)) { button.setAttribute("aria-label", copyButtonAriaLabel(button)) }
  }

  function showCopyFeedback(button, copied) {
    window.clearTimeout(copyFeedbackTimers.get(button))
    const feedback = copied ? "Copied" : "Copy failed"
    button.dataset.copyLabel = feedback
    const status = document.getElementById("copy-status")
    if (status) {
      status.textContent = ""
      window.requestAnimationFrame(() => { status.textContent = feedback })
    }
    copyFeedbackTimers.set(
      button,
      window.setTimeout(() => {
        button.dataset.copyLabel = "Copy"
        copyFeedbackTimers.delete(button)
      }, COPY_FEEDBACK_MS),
    )
  }

  async function copyButtonText(button, text) {
    const value = String(text || "").trim()
    if (!value) {
      showCopyFeedback(button, false)
      return
    }
    let copied = false
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(value)
        copied = true
      }
    } catch (_error) {}
    showCopyFeedback(button, copied)
  }

  function syncPressedButtonGroup(rows, activeValue, isActive = (value, current) => value === current) {
    for (const [value, button] of rows || []) {
      if (!(button instanceof HTMLButtonElement)) { continue }
      const active = Boolean(isActive(value, activeValue))
      button.classList.toggle("is-active", active)
      button.setAttribute("aria-pressed", active ? "true" : "false")
    }
  }

  function installRelatedMenu() {
    const nav = window.document?.querySelector(".related-nav")
    if (!nav) return
    const toggle = nav.querySelector(".related-menu-toggle")
    const links = nav.querySelector(".related-menu-links")

    function setOpen(open) {
      links.hidden = !open
      toggle.setAttribute("aria-expanded", String(open))
    }

    toggle.addEventListener("click", () => setOpen(links.hidden))

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && !links.hidden) {
        event.preventDefault()
        event.stopPropagation()
        setOpen(false)
        toggle.focus()
      } else if (nav.contains(event.target)) {
        event.stopPropagation()
      }
    })

    function closeFromOutside(event) {
      if (!links.hidden && !nav.contains(event.target)) setOpen(false)
    }

    document.addEventListener("focusin", closeFromOutside)
    document.addEventListener("click", closeFromOutside)
  }

  function installSelectorTaps() {
    let tap = null
    const cancel = () => { tap = null }

    document.addEventListener(
      "touchstart",
      (event) => {
        cancel()
        if (event.touches.length !== 1) return
        const group = event.target.closest?.(".text-controls, .mode-toggle, .board-display-controls, .analysis-toolbar")
        if (!group) return
        if (event.target.closest("input, select, textarea, a")) return
        const button = event.target.closest("button")
        if (holdButtons.has(button)) return
        const touch = event.touches[0]
        tap = { group, button, identifier: touch.identifier, x: touch.clientX, y: touch.clientY }
      },
      { capture: true, passive: true },
    )
    document.addEventListener(
      "touchmove",
      (event) => {
        if (!tap) return
        const touch = event.touches[0]
        if (
          event.touches.length !== 1 ||
          touch.identifier !== tap.identifier ||
          Math.hypot(touch.clientX - tap.x, touch.clientY - tap.y) > SELECTOR_TAP_MOVEMENT_PX
        ) { cancel() }
      },
      { capture: true, passive: true },
    )
    document.addEventListener(
      "touchend",
      (event) => {
        const completed = tap
        cancel()
        if (!completed || event.touches.length || event.defaultPrevented || !event.cancelable) return
        const touch = event.changedTouches[0]
        if (
          touch.identifier !== completed.identifier ||
          !completed.group.isConnected ||
          Math.hypot(touch.clientX - completed.x, touch.clientY - completed.y) > SELECTOR_TAP_MOVEMENT_PX
        )
          return

        // Complete the tap here so adjacent taps cannot become a native zoom gesture.
        event.preventDefault()
        const button = completed.button
        if (button?.isConnected && !button.disabled && button.getAttribute("aria-disabled") !== "true") {
          button.click()
        }
      },
      { capture: true, passive: false },
    )
    for (const eventName of ["touchcancel", "scroll", "contextmenu"]) {
      document.addEventListener(eventName, cancel, { capture: true, passive: true })
    }
    window.addEventListener("blur", cancel)
  }

  function createModeButtonGroup({ state, field, rows, render = null }) {
    const allowedValues = rows.map(([value]) => String(value))
    const fallback = allowedValues[0]

    function normalizeMode(mode) {
      const modeText = String(mode || "")
      return allowedValues.includes(modeText) ? modeText : fallback
    }

    function sync() { syncPressedButtonGroup(rows, normalizeMode(state[field])) }

    function set(mode) {
      const nextMode = normalizeMode(mode)
      if (state[field] === nextMode) { return }
      state[field] = nextMode
      if (typeof render === "function") { render() }
    }

    function toggle() {
      const currentMode = normalizeMode(state[field])
      const currentIndex = allowedValues.indexOf(currentMode)
      const nextIndex = currentIndex < 0 ? 0 : (currentIndex + 1) % allowedValues.length
      set(allowedValues[nextIndex])
    }

    return { set, sync, toggle }
  }

  function isBoardShortcutSelect(event) {
    return (
      event.target instanceof HTMLElement &&
      event.target.matches("select[data-board-shortcuts]") &&
      !["Escape", "Tab", "F4"].includes(event.key)
    )
  }

  function shouldIgnoreGlobalKeydown(event) {
    return shouldIgnoreBoardKeydown(event) || event.metaKey || event.ctrlKey
  }

  function shouldIgnoreBoardKeydown(event) {
    if (!event || event.defaultPrevented || event.altKey || event.isComposing) {
      return true
    }
    const target = event.target
    if (target instanceof HTMLElement) {
      const tag = target.tagName.toLowerCase()
      if (
        tag === "input" ||
        tag === "textarea" ||
        (tag === "select" && !isBoardShortcutSelect(event)) ||
        target.closest(".related-nav") ||
        target.isContentEditable
      ) { return true }
    }
    return false
  }

  function installPositionClipboard({ copy, paste }) {
    function canHandle(event) {
      if (event.defaultPrevented || !event.clipboardData) { return false }
      const target = event.target
      return !(target instanceof HTMLElement && (target.matches("input, textarea") || target.isContentEditable))
    }

    window.addEventListener("copy", (event) => {
      if (!canHandle(event) || window.getSelection()?.toString()) { return }
      const text = copy()
      if (!text) { return }
      event.clipboardData.setData("text/plain", text)
      event.preventDefault()
    })
    window.addEventListener("paste", (event) => {
      if (!canHandle(event)) { return }
      const text = event.clipboardData.getData("text/plain").trim()
      if (text && paste(text)) { event.preventDefault() }
    })
  }

  function pastedPosition(text, pagePath) {
    const index = text.indexOf("#")
    if (index < 0) { return text }
    if (index > 0 && !pagePath.test(text.slice(0, index))) { return null }
    try { return decodeURIComponent(text.slice(index + 1)).trim() || null } catch { return null }
  }

  function pastedHexPosition(text) {
    return pastedPosition(text, /(?:^|\/)(?:openings\.html|hex\.html|hexworld\.org\/board\/?)(?:\?.*)?$/i)
  }

  function installLineInput({
    input,
    button,
    status,
    getCurrentText,
    loadInput,
    loadClipboard,
    readClipboard = () => window.navigator?.clipboard?.readText?.(),
  }) {
    let request = 0
    let knownInput = input.value
    let knownText = getCurrentText()

    function cancelPending() { request += 1 }

    function sync() {
      const current = getCurrentText()
      if (input.value !== knownInput || current !== knownText) cancelPending()
      knownInput = input.value
      knownText = current
      button.textContent = input.value === current ? "Paste" : "Load"
    }

    async function activate() {
      sync()
      if (input.value !== getCurrentText()) {
        cancelPending()
        loadInput(input.value)
        sync()
        return
      }
      const pendingRequest = ++request
      const startingText = getCurrentText()
      const startingInput = input.value
      const isCurrent = () =>
        pendingRequest === request && input.value === startingInput && getCurrentText() === startingText
      let text
      try {
        // Start the read during the button's user activation, before yielding.
        const pending = readClipboard()
        if (pending === undefined) {
          status.textContent = "Clipboard access is unavailable. Paste into the line field."
          return
        }
        text = await pending
      } catch (_error) {
        if (isCurrent()) status.textContent = "Could not read clipboard. Paste into the line field."
        return
      }
      if (!isCurrent()) return
      if (!text.trim()) {
        status.textContent = "Clipboard is empty."
        return
      }
      if (!loadClipboard(text)) status.textContent = "Clipboard does not contain a supported position."
      sync()
    }

    installPositionClipboard({
      copy: getCurrentText,
      paste(text) {
        // A single-line input would strip newlines between numbered moves.
        loadInput(text)
        sync()
        return true
      },
    })
    input.addEventListener("input", sync)
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault()
        cancelPending()
        const loaded = loadInput(input.value)
        sync()
        if (loaded) input.blur()
      } else if (event.key === "Escape") {
        cancelPending()
        input.value = getCurrentText()
        status.textContent = ""
        sync()
        input.blur()
      }
    })
    button.addEventListener("click", activate)
    sync()
    return { sync, cancelPending }
  }

  function handlePageButtonClick(event, url, action) {
    if (!event || event.defaultPrevented || event.button !== 0) { return false }
    event.preventDefault()
    if (event.metaKey || event.ctrlKey) {
      window.open(String(url), "_blank", "noopener")
      return true
    }
    action?.()
    return true
  }

  function appendShortcutKeys(container, shortcut) {
    if (Array.isArray(shortcut.keys) && shortcut.keys.length > 0) {
      shortcut.keys.forEach((key, index) => {
        if (index > 0) { container.append(document.createTextNode("/")) }
        const kbd = document.createElement("kbd")
        kbd.textContent = key
        container.append(kbd)
      })
      return
    }
    container.append(document.createTextNode(shortcut.action || ""))
  }

  function appendShortcutPair(container, shortcut) {
    const pair = document.createElement("span")
    pair.className = "shortcut-help-pair"
    appendShortcutKeys(pair, shortcut)
    pair.append(document.createTextNode(`:${shortcut.text}`))
    container.append(pair)
  }

  function renderShortcutHelpPopover(popover, groups) {
    if (!(popover instanceof HTMLElement)) { return }
    popover.replaceChildren()
    popover.setAttribute("aria-label", "Shortcuts")

    const title = document.createElement("h2")
    title.textContent = "Help (? to hide)"
    popover.append(title)

    for (const group of groups) {
      const section = document.createElement("section")
      section.className = "shortcut-help-section"

      const heading = document.createElement("h3")
      heading.textContent = group.title
      section.append(heading)

      for (const line of group.lines) {
        const row = document.createElement("p")
        row.className = "shortcut-help-line"
        for (const shortcut of line) { appendShortcutPair(row, shortcut) }
        section.append(row)
      }

      popover.append(section)
    }
  }

  function installEditorHelp({ link, popover, actions, extraGroups = [], copyLabel = "copy" }) {
    const navigation = [
      { keys: ["p"], text: "prev" },
      { keys: ["n"], text: "next" },
      { keys: ["f"], text: "first" },
      { keys: ["l"], text: "last" },
    ]
    if (actions.endTurn) { navigation.push({ keys: ["enter", ";"], text: "end turn" }) }
    const navigationLines = [navigation]
    if (actions.goSibling) {
      navigationLines.push([{ keys: ["←", "→"], text: "branch" }, { keys: ["shift+←", "shift+→"], text: "move branch" }])
    }
    const moves = []
    if (actions.pass) { moves.push({ keys: ["shift+p"], text: "pass" }) }
    if (actions.toggleSwap) { moves.push({ keys: ["s"], text: "swap" }) }
    const display = [{ keys: ["c"], text: "coords" }, { keys: ["m"], text: "moves" }]
    if (actions.toggleOrientation) { display.push({ keys: ["shift+o"], text: "orient" }) }
    display.push({ keys: ["+", "−"], text: "size" })
    renderShortcutHelpPopover(popover, [
      { title: "Navigation", lines: navigationLines },
      {
        title: "Moves / edit",
        lines: [
          ...(moves.length ? [moves] : []),
          [{ action: "left-drag", text: "move stone" }, { keys: ["del"], text: "delete tail" }],
          [{ keys: ["ctrl+z"], text: "undo" }, { keys: ["ctrl+y"], text: "redo" }, { keys: ["shift+n"], text: "new" }],
          [{ keys: ["ctrl+v"], text: "load" }, { keys: ["ctrl+c"], text: copyLabel }],
        ],
      },
      { title: "Display", lines: [display] },
      ...extraGroups,
    ])

    function placeShortcutHelpPopover() {
      if (!popover.matches(":popover-open")) { return }
      const margin = 12
      const linkRect = link.getBoundingClientRect()
      const popoverRect = popover.getBoundingClientRect()
      const maxLeft = Math.max(margin, window.innerWidth - popoverRect.width - margin)
      const left = Math.min(maxLeft, Math.max(margin, linkRect.right - popoverRect.width))
      const maxTop = Math.max(margin, window.innerHeight - popoverRect.height - margin)
      const linkIsInView = linkRect.bottom >= margin && linkRect.top <= window.innerHeight - margin
      const below = linkRect.bottom + 8
      const above = linkRect.top - popoverRect.height - 8
      const preferredTop = linkIsInView
        ? below + popoverRect.height <= window.innerHeight - margin
          ? below
          : above
        : maxTop
      const top = Math.min(maxTop, Math.max(margin, preferredTop))
      popover.style.left = `${left}px`
      popover.style.top = `${top}px`
    }

    popover.addEventListener("toggle", (event) => {
      link.setAttribute("aria-expanded", String(event.newState === "open"))
      placeShortcutHelpPopover()
    })
    window.addEventListener("resize", placeShortcutHelpPopover)
    window.addEventListener("scroll", placeShortcutHelpPopover, true)
    return () => popover.togglePopover()
  }

  function installBoardShortcuts(display, redraw, actions) {
    function showCoords(on) {
      if (display.showCoords === on) { return }
      display.showCoords = on
      redraw()
    }

    window.addEventListener("keydown", (event) => {
      if (!event.shiftKey && event.key.toLowerCase() === "c" && !shouldIgnoreGlobalKeydown(event)) {
        event.preventDefault()
        showCoords(true)
        return
      }
      handleStandardKeydown(event, actions)
    })
    window.addEventListener("keyup", (event) => {
      if (event.key.toLowerCase() === "c") { showCoords(false) }
    })
    window.addEventListener("blur", () => showCoords(false))
  }

  function handleStandardKeydown(event, actions) {
    if (shouldIgnoreGlobalKeydown(event)) { return false }
    const key = event.key.toLowerCase()
    function run(action, repeat = false) {
      if (!action) { return false }
      event.preventDefault()
      if (repeat || !event.repeat) { action() }
      return true
    }

    if (event.shiftKey && key === "n") { return run(actions.newGame) }
    if (event.shiftKey && key === "p") { return run(actions.pass, true) }
    if (event.shiftKey && key === "o") { return run(actions.toggleOrientation) }
    if (key === "m") { return run(actions.toggleMoveNumbers) }
    if (key === "?") { return run(actions.toggleHelp) }
    if (key === "s") { return run(actions.toggleSwap) }
    if (key === "t") { return run(actions.toggleTenuki ?? actions.toggleOverlayMode) }
    if (key === "enter" || key === ";") {
      if (event.target?.closest?.("button,a")) { return false }
      return run(actions.endTurn)
    }
    if (actions.stepSize && ["+", "=", "-", "_"].includes(key)) {
      return run(() => actions.stepSize(key === "+" || key === "=" ? 1 : -1), true)
    }
    if (actions.goSibling && (key === "arrowleft" || key === "arrowright")) {
      const navigate = event.shiftKey ? actions.shiftBranch : actions.goSibling
      return run(() => navigate(key === "arrowleft" ? -1 : 1), true)
    }
    if (key === "p" || key === "arrowleft" || key === "arrowup") { return run(actions.goPrevious, true) }
    if (key === "n" || key === "arrowright" || key === "arrowdown") { return run(actions.goNext, true) }
    if (key === "f") { return run(actions.goFirst) }
    if (key === "l") { return run(actions.goLast) }
    if (key === "backspace" || key === "delete") {
      if (actions.canDelete && !actions.canDelete()) { return false }
      return run(actions.deleteFromCursor, true)
    }
    return false
  }

  function setButtonDisabledState(button, disabled, tabIndex) {
    if (!(button instanceof HTMLButtonElement)) { return }
    button.disabled = false
    button.setAttribute("aria-disabled", disabled ? "true" : "false")
    button.tabIndex = tabIndex
  }

  function setButtonDisabled(button, disabled) { setButtonDisabledState(button, disabled, disabled ? -1 : 0) }

  function setNavButtonDisabled(button, disabled) { setButtonDisabledState(button, disabled, -1) }

  function navButtonDisabled(button) { return button?.getAttribute("aria-disabled") === "true" }

  function setSvgViewBoxFromPixels(svg, pixels, padding = 0) {
    if (!(svg instanceof SVGSVGElement) || !Array.isArray(pixels) || pixels.length === 0) { return }
    const xs = pixels.map((point) => point[0])
    const ys = pixels.map((point) => point[1])
    const pad = Number(padding) || 0
    const minX = Math.min(...xs) - pad
    const maxX = Math.max(...xs) + pad
    const minY = Math.min(...ys) - pad
    const maxY = Math.max(...ys) + pad
    svg.setAttribute("viewBox", `${minX} ${minY} ${maxX - minX} ${maxY - minY}`)
  }

  function readAsciiMagic(view, offset = 0, length = 4) {
    const chars = []
    for (let idx = 0; idx < length; idx += 1) { chars.push(String.fromCharCode(view.getUint8(Number(offset) + idx))) }
    return chars.join("")
  }

  function createMetricGrid(intervals, shoulder) {
    const grids = []
    const scale = (980 - intervals) / (intervals - 2 * shoulder / 3)
    return function metricGrid(index, offset = 0) {
      const x = Math.imul(index ^ (index >>> 16), 0x7feb352d)
      const phase = ((Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 26) + offset) & 63
      if (grids[phase]) return grids[phase]

      const levels = Uint16Array.from({ length: intervals + 21 }, (_, i) => {
        if (i <= 11) return i
        if (i >= 9 + intervals) return i + 980 - intervals
        const u = i - 10 + (phase + 0.5) / 64 - 0.5
        const z = Math.min(u, intervals - u)
        const t = Math.min(1, z / shoulder)
        const distance = z + scale * (shoulder * t * t * (1 - t / 3) + Math.max(0, z - shoulder))
        return Math.round(u < intervals / 2 ? 10 + distance : 990 - distance)
      })
      const nearest = new Uint8Array(1001)
      let i = 0
      for (let value = 0; value <= 1000; value += 1) {
        if (i + 1 < levels.length && 2 * value >= levels[i] + levels[i + 1] + phase % 2) i += 1
        nearest[value] = i
      }
      grids[phase] = { levels, nearest }
      return grids[phase]
    }
  }

  function readBitplaneValue(view, offset, valueCount, valueIndex, bits) {
    let value = 0
    let bitIndex = valueIndex
    for (let bit = 0; bit < bits; bit += 1, bitIndex += valueCount) {
      const byte = view.getUint8(offset + (bitIndex >>> 3))
      value = (value << 1) | ((byte >>> (bitIndex & 7)) & 1)
    }
    return value
  }

  function bitmapRankCheckpoints(bitmap, bitCount, interval) {
    const checkpoints = new Uint32Array(Math.ceil(bitCount / interval) + 1)
    let rank = 0
    const byteCount = Math.ceil(bitCount / 8)
    for (let byte = 0; byte < byteCount; byte += 1) {
      if ((byte * 8) % interval === 0) checkpoints[(byte * 8) / interval] = rank
      rank += BYTE_POPCOUNTS[bitmap[byte]]
    }
    if (bitCount & 7) rank -= BYTE_POPCOUNTS[bitmap[byteCount - 1] >>> (bitCount & 7)]
    checkpoints[checkpoints.length - 1] = rank
    return checkpoints
  }

  function bitmapRankBefore(bitmap, checkpoints, index, interval) {
    const checkpoint = Math.floor(index / interval)
    let rank = checkpoints[checkpoint]
    const end = index >>> 3
    for (let byte = (checkpoint * interval) / 8; byte < end; byte += 1) { rank += BYTE_POPCOUNTS[bitmap[byte]] }
    if (index & 7) rank += BYTE_POPCOUNTS[bitmap[end] & ((1 << (index & 7)) - 1)]
    return rank
  }

  function readUvarintAt(bytes, offset) {
    let value = 0
    let multiplier = 1
    let byte
    do {
      byte = bytes[offset++]
      value += (byte & 127) * multiplier
      multiplier *= 128
    } while (byte & 128)
    return { value, offset }
  }

  function cancelDataLoad(state) {
    state.loading?.controller.abort()
    state.loading = null
  }

  function createKeyedDataLoader({ state, load, render }) {
    const cache = new Map()
    return async (key) => {
      if (state.loading?.key === key) { return state.loading.promise }
      cancelDataLoad(state)
      const cached = cache.get(key)
      const hadError = Boolean(state.dataError)
      state.dataError = null
      if (cached && cached === state.data) { return cached }

      const pending = { key, controller: new AbortController() }
      state.loading = pending
      pending.promise = (async () => {
        try {
          const data = await (cached || load(key, pending.controller.signal))
          if (state.loading !== pending) { return }
          cache.set(key, data)
          state.data = data
          return data
        } catch (error) {
          if (state.loading === pending && error?.name !== "AbortError") {
            state.dataError = String(error instanceof Error ? error.message : error)
          }
        } finally {
          if (state.loading === pending) { state.loading = null }
        }
      })()
      if (!state.data || hadError) { render() }
      return pending.promise
    }
  }

  function holdRepeatInterval(repeatCount) {
    const count = Math.max(1, Number(repeatCount) || 1)
    return HOLD_REPEAT_INTERVAL_NUMERATOR_MS / count ** (2 / 3)
  }

  function installHoldButton(button, action, isDisabled = null) {
    if (!(button instanceof HTMLButtonElement) || typeof action !== "function") { return }
    holdButtons.add(button)

    const disabled = () => (typeof isDisabled === "function" ? Boolean(isDisabled()) : navButtonDisabled(button))

    let timerId = null
    let repeatCount = 0
    let pointerActive = false

    const stopHold = () => {
      if (timerId !== null) {
        window.clearTimeout(timerId)
        timerId = null
      }
      repeatCount = 0
      pointerActive = false
      button.classList.remove("is-holding")
    }

    const scheduleRepeat = (delayMs) => {
      timerId = window.setTimeout(() => {
        timerId = null
        if (!pointerActive) { return }
        if (!action() || disabled()) {
          stopHold()
          return
        }
        repeatCount += 1
        scheduleRepeat(holdRepeatInterval(repeatCount))
      }, delayMs)
    }

    button.addEventListener("pointerdown", (event) => {
      if (disabled() || event.button > 0) { return }
      event.preventDefault()
      stopHold()
      pointerActive = true
      button.classList.add("is-holding")
      try { button.setPointerCapture(event.pointerId) } catch (_error) {}
      if (!action() || disabled()) {
        stopHold()
        return
      }
      repeatCount = 1
      scheduleRepeat(holdRepeatInterval(repeatCount))
    })
    button.addEventListener("pointerup", stopHold)
    button.addEventListener("pointercancel", stopHold)
    button.addEventListener("lostpointercapture", stopHold)
    button.addEventListener("click", (event) => {
      if (event.detail > 0) {
        event.preventDefault()
        return
      }
      if (disabled()) {
        event.preventDefault()
        return
      }
      action()
    })
    window.addEventListener("pointerup", stopHold)
    window.addEventListener("pointercancel", stopHold)
    window.addEventListener("blur", stopHold)
  }

  function createBoardSizeStep(sizes, getSize, change) {
    return (delta) => {
      const size = sizes[sizes.indexOf(getSize()) + delta]
      return size !== undefined && change(size)
    }
  }

  function installBoardSizeStepper({
    container, sizes, getSize, onChange, parse = Number, display = String,
  }) {
    const input = container.querySelector("#size-input")
    const prev = container.querySelector("#size-prev-btn")
    const next = container.querySelector("#size-next-btn")
    let shownSize

    function restore() { input.value = String(display(getSize())) }

    function sync() {
      const size = getSize()
      // An analysis result may redraw the board while a size is being typed.
      if (size !== shownSize || input !== document.activeElement) restore()
      shownSize = size
      setButtonDisabled(prev, size === sizes[0])
      setButtonDisabled(next, size === sizes.at(-1))
    }

    function change(size) {
      if (size === getSize() || !sizes.includes(size)) {
        restore()
        return false
      }
      onChange(size)
      return true
    }

    const step = createBoardSizeStep(sizes, getSize, change)

    function apply() {
      const text = input.value.trim()
      change(text ? parse(text) : null)
    }

    for (const name of ["contextmenu", "selectstart"]) {
      container.addEventListener(name, (event) => event.preventDefault(), { capture: true })
    }
    installHoldButton(prev, () => step(-1))
    installHoldButton(next, () => step(1))
    input.addEventListener("change", apply)
    input.addEventListener("blur", restore)
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        apply()
        input.blur()
      } else if (event.key === "Escape") {
        restore()
        input.blur()
      }
    })
    return { sync, step }
  }

  function installEditShortcuts(undo, redo) {
    window.addEventListener("keydown", (event) => {
      if (!(event.ctrlKey || event.metaKey) || shouldIgnoreBoardKeydown(event)) { return }
      const key = event.key.toLowerCase()
      if (key !== "z" && key !== "y") { return }
      event.preventDefault()
      if (key === "y" || event.shiftKey) { redo() } else { undo() }
    })
  }

  function installEditControls(container, { undo, redo, deleteFromCursor, canUndo, canRedo }) {
    const undoButton = container.querySelector("#move-undo-btn")
    const redoButton = container.querySelector("#move-redo-btn")
    const deleteButton = container.querySelector("#move-delete-btn")
    for (const [button, action] of [[undoButton, undo], [redoButton, redo], [deleteButton, deleteFromCursor]]) {
      button.addEventListener("click", () => {
        if (!navButtonDisabled(button)) { action() }
      })
    }
    installEditShortcuts(undo, redo)
    return (atStart, atEnd) => {
      const label = !atEnd ? "Delete tail" : atStart ? "Delete move" : "Delete current move"
      deleteButton.title = label
      deleteButton.setAttribute("aria-label", label)
      setNavButtonDisabled(undoButton, !canUndo())
      setNavButtonDisabled(redoButton, !canRedo())
      setNavButtonDisabled(deleteButton, atStart && atEnd)
    }
  }

  function installMoveNavigation({
    container,
    goFirst,
    goPrevious,
    goNext,
    goLast,
    edits,
    setDisabled = setNavButtonDisabled,
  }) {
    const syncEdits = edits && installEditControls(container, edits)
    const first = container.querySelector("#move-first-btn")
    const previous = container.querySelector("#move-prev-btn")
    const next = container.querySelector("#move-next-btn")
    const last = container.querySelector("#move-last-btn")
    for (const eventName of ["contextmenu", "selectstart"]) {
      container.addEventListener(
        eventName,
        (event) => { event.preventDefault() },
        { capture: true },
      )
    }
    for (const [button, navigate] of [[first, goFirst], [last, goLast]]) {
      button.addEventListener("click", () => {
        if (!navButtonDisabled(button)) { navigate() }
      })
    }
    installHoldButton(previous, goPrevious)
    installHoldButton(next, goNext)
    return {
      sync({ atStart, atEnd }) {
        setDisabled(first, atStart)
        setDisabled(previous, atStart)
        setDisabled(next, atEnd)
        setDisabled(last, atEnd)
        syncEdits?.(atStart, atEnd)
      },
    }
  }

  function metricHeatFill(
    value,
    { lowRgb = THEME.CANDIDATE_LOW, highRgb = THEME.CANDIDATE_HIGH, exponent = 0.9 } = {},
  ) { return rgbText(lerpRgb(lowRgb, highRgb, clamp01(value) ** exponent)) }

  function analysisHeatFill({ weight, topWeight, value }) {
    const ratio = Math.log(Math.max(1, weight)) / Math.log(Math.max(2, topWeight))
    const t = clamp01(ratio) ** 1.1 + 0.35 * ((value - 0.5) * 2)
    return rgbText(lerpRgb(THEME.CANDIDATE_LOW, THEME.CANDIDATE_HIGH, t))
  }

  function analysisOverlayFill(overlay, { mode = "winrate", emptyFill = "" } = {}) {
    if (!overlay) { return emptyFill }
    if (mode === "prior") {
      if (!Number.isFinite(overlay.prior)) return emptyFill
      return overlay.isTopPrior ? rgbText(THEME.ANALYSIS_BEST_RGB) : metricHeatFill(overlay.prior)
    }
    if (mode === "draw") {
      if (!Number.isFinite(overlay.drawrate)) return emptyFill
      return metricHeatFill(overlay.drawrate, { lowRgb: THEME.DRAW_LOW, highRgb: THEME.DRAW_RGB })
    }

    if (!Number.isFinite(overlay.winrate)) return emptyFill
    if (overlay.isTopMove) return rgbText(THEME.ANALYSIS_BEST_RGB)
    return analysisHeatFill({ weight: overlay.visits, topWeight: overlay.topVisits, value: overlay.winrate })
  }

  function renderAnalysisPv(boardSvg, pv, toPlay, boardSize, labelForMove, firstMoveText) {
    if (!Array.isArray(pv) || pv.length < 2) return
    for (let i = 0; i < pv.length; i++) {
      const move = pv[i]
      const col = (move % boardSize) + 1
      const row = Math.floor(move / boardSize) + 1
      const rgb = (toPlay === "red") === (i % 2 === 0) ? THEME.RED_RGB : THEME.BLUE_RGB
      const hex = boardSvg.appendHex(col, row, {
        fill: rgbText(lerpRgb(rgb, THEME.OFF_WHITE_RGB, 0.5)),
        stroke: THEME.GRID_EDGE,
        strokeWidth: 1,
        className: "board-pv-ghost",
      })
      if (labelForMove) { boardSvg.appendText(hex.cx, hex.cy, labelForMove(col, row)) } else if (i === 0) {
        const { primary, secondary } = firstMoveText
        if (primary && secondary) boardSvg.appendStackedText(hex.cx, hex.cy, primary, secondary)
        else if (primary || secondary) boardSvg.appendText(hex.cx, hex.cy, primary || secondary)
      } else { boardSvg.appendText(hex.cx, hex.cy, String(i + 1), "board-pv-label") }
    }
  }

  function renderMoveList({ container, parts, currentMoveCount, activateLine }) {
    container.replaceChildren()
    const links = []
    const lastRowPly = parts.length > 0 ? (Math.ceil(parts.length / 2) - 1) * 2 + 1 : 1
    const plyWidth = `${lastRowPly}.`.length
    container.style.setProperty("--move-list-ply-width", `${plyWidth}ch`)
    for (let i = 0; i < parts.length; i += 2) {
      const row = document.createElement("div")
      row.className = "move-list-row"

      const ply = document.createElement("span")
      ply.className = "move-list-ply"
      ply.textContent = `${i + 1}.`
      row.appendChild(ply)

      for (let j = i; j < i + 2; j += 1) {
        const part = parts[j]
        if (part) {
          const move = document.createElement("span")
          const classes = ["move-list-move", "move-list-link"]
          if (part.isFuture) { classes.push("move-list-future") } else { classes.push(j % 2 === 0 ? "move-list-red" : "move-list-blue") }
          move.className = classes.join(" ")
          move.setAttribute("role", "button")
          move.tabIndex = 0
          move.textContent = String(part.text || "")
          if (j + 1 === Number(currentMoveCount)) { move.dataset.currentMove = "true" }
          const activate = () => { activateLine(part.line) }
          move.addEventListener("click", activate)
          move.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault()
              activate()
            }
          })
          row.appendChild(move)
          links.push(move)
        } else {
          const empty = document.createElement("span")
          empty.className = "move-list-move"
          row.appendChild(empty)
        }
      }

      container.appendChild(row)
    }
    scrollChildIntoView(container, links[currentMoveCount - 1])

    return (index) => {
      if (currentMoveCount !== index) {
        if (currentMoveCount) { delete links[currentMoveCount - 1].dataset.currentMove }
        for (let i = Math.min(index, currentMoveCount); i < Math.max(index, currentMoveCount); i += 1) {
          const color = i % 2 === 0 ? "move-list-red" : "move-list-blue"
          if (i < index) { links[i].classList.replace("move-list-future", color) }
          else { links[i].classList.replace(color, "move-list-future") }
        }
        if (index) { links[index - 1].dataset.currentMove = "true" }
        currentMoveCount = index
      }
      scrollChildIntoView(container, links[Math.max(0, index - 1)])
    }
  }

  function scrollChildIntoView(container, child, { inline = false } = {}) {
    if (!(container instanceof HTMLElement) || !(child instanceof HTMLElement)) { return }
    const containerRect = container.getBoundingClientRect()
    const childRect = child.getBoundingClientRect()
    const childTop = container.scrollTop + (childRect.top - containerRect.top)
    const childBottom = container.scrollTop + (childRect.bottom - containerRect.top)
    const visibleTop = container.scrollTop
    const visibleBottom = visibleTop + container.clientHeight
    if (childTop < visibleTop) { container.scrollTop = childTop } else if (childBottom > visibleBottom) { container.scrollTop = childBottom - container.clientHeight }

    if (!inline) { return }
    const childLeft = container.scrollLeft + (childRect.left - containerRect.left)
    const childRight = container.scrollLeft + (childRect.right - containerRect.left)
    const visibleLeft = container.scrollLeft
    const visibleRight = visibleLeft + container.clientWidth
    if (childLeft < visibleLeft) { container.scrollLeft = childLeft } else if (childRight > visibleRight) { container.scrollLeft = childRight - container.clientWidth }
  }

  function createSvgTools({
    board, hexSize, defaultFill, defaultStroke, defaultStrokeWidth, projectPoint = null, layer = board,
  }) {
    let boardOrientation = "flat"
    let boardProjection = BOARD_PROJECTIONS.flat
    const pointPixels = new Map()
    const polygonPoints = new Map()
    const retainedNodes = {}
    const clickHandlers = new WeakMap()
    const shapeAttributes = new WeakMap()
    let frame = null
    let hoverTurn = null

    function createNode(tagName) { return document.createElementNS(SVG_NS, tagName) }

    function pointToPixel(col, row) {
      const key = `${col},${row}`
      if (!pointPixels.has(key))
        pointPixels.set(
          key,
          projectPoint
            ? projectPoint(hexSize, col, row, boardOrientation)
            : boardProjection.pointToPixel(hexSize, col, row),
        )
      return pointPixels.get(key)
    }

    function hexCorner(cx, cy, size, index) { return boardProjection.hexCorner(cx, cy, size, index) }

    function hexPolygonPoints(pixel, size) {
      let points = polygonPoints.get(size)
      if (!points) {
        points = new Map()
        polygonPoints.set(size, points)
      }
      if (!points.has(pixel)) points.set(pixel, boardProjection.hexPolygonPoints(...pixel, size))
      return points.get(pixel)
    }

    function setBoardOrientation(orientation) {
      const projection = boardProjectionForOrientation(orientation)
      if (projection === boardProjection) return false
      boardProjection = projection
      boardOrientation = orientation
      pointPixels.clear()
      polygonPoints.clear()
      return true
    }

    function setHoverTurn(toPlay) {
      if (toPlay === hoverTurn) return
      hoverTurn = toPlay
      board.style.setProperty("--hover-fill", turnRgbaText(toPlay, 0.12))
      board.style.setProperty("--hover-outline", rgbText(turnRgb(toPlay)))
    }

    // Only study boards have exclusive control of SVG attributes for the frame.
    function beginFrame({ cacheShapes = false } = {}) {
      frame = { counts: {}, cursor: layer.firstChild, stackedText: [], cacheShapes }
    }

    function endFrame() {
      while (frame.cursor) {
        const node = frame.cursor
        frame.cursor = node.nextSibling
        node.remove()
      }
      for (const [tag, nodes] of Object.entries(retainedNodes)) nodes.length = frame.counts[tag] || 0
      // Measure all labels before moving any of them so the browser can reuse layout.
      const positions = frame.stackedText.map(([top, bottom, centerY]) => stackedTextPositions(top, bottom, centerY))
      frame.stackedText.forEach(([top, bottom], i) => placeStackedText(top, bottom, positions[i]))
      frame = null
    }

    function drawingNode(tagName, attributes) {
      let node
      if (frame) {
        const nodes = (retainedNodes[tagName] ||= [])
        const count = frame.counts[tagName] || 0
        frame.counts[tagName] = count + 1
        node = nodes[count] ||= createNode(tagName)
        if (frame.cacheShapes) {
          const previous = shapeAttributes.get(node)
          for (const name in previous) {
            if (!(name in attributes)) node.removeAttribute(name)
          }
          for (const name in attributes) {
            if (previous?.[name] !== attributes[name]) node.setAttribute(name, attributes[name])
          }
          shapeAttributes.set(node, attributes)
          return node
        }
      } else { node = createNode(tagName) }
      for (const name of node.getAttributeNames()) {
        if (!(name in attributes)) node.removeAttribute(name)
      }
      for (const name of Object.keys(attributes)) {
        const text = String(attributes[name])
        if (node.getAttribute(name) !== text) node.setAttribute(name, text)
      }
      return node
    }

    function appendNode(node) {
      if (!frame) {
        layer.appendChild(node)
        return
      }
      if (frame.cacheShapes && node.localName !== "text") {
        while (frame.cursor?.localName === "text") {
          const label = frame.cursor
          frame.cursor = label.nextSibling
          label.remove()
        }
      }
      if (node === frame.cursor) { frame.cursor = node.nextSibling }
      else { layer.insertBefore(node, frame.cursor) }
    }

    function pixelsFromPoints(points) {
      return (Array.isArray(points) ? points : [])
        .filter((point) => point && Number.isFinite(point.col) && Number.isFinite(point.row))
        .map((point) => pointToPixel(point.col, point.row))
    }

    function setViewBoxFromPoints({ boardPoints, coordPoints, extraPoints = null, viewPadding, coordViewPadding }) {
      const boardPixels = pixelsFromPoints(boardPoints)
      const coordPixels = pixelsFromPoints(coordPoints)
      const extraPixels = pixelsFromPoints(extraPoints)
      const boardXs = boardPixels.map((point) => point[0])
      const boardYs = boardPixels.map((point) => point[1])
      const coordXs = coordPixels.map((point) => point[0])
      const coordYs = coordPixels.map((point) => point[1])
      const primaryMinX = Math.min(Math.min(...boardXs) - viewPadding, Math.min(...coordXs) - coordViewPadding)
      const primaryMaxX = Math.max(Math.max(...boardXs) + viewPadding, Math.max(...coordXs) + coordViewPadding)
      const primaryMinY = Math.min(Math.min(...boardYs) - viewPadding, Math.min(...coordYs) - coordViewPadding)
      const primaryMaxY = Math.max(Math.max(...boardYs) + viewPadding, Math.max(...coordYs) + coordViewPadding)
      let minX = primaryMinX
      let maxX = primaryMaxX
      let minY = primaryMinY
      let maxY = primaryMaxY
      if (extraPixels.length > 0) {
        const extraXs = extraPixels.map((point) => point[0])
        const extraYs = extraPixels.map((point) => point[1])
        const extraMinX = Math.min(...extraXs) - viewPadding
        const extraMaxX = Math.max(...extraXs) + viewPadding
        const extraMinY = Math.min(...extraYs) - viewPadding
        const extraMaxY = Math.max(...extraYs) + viewPadding
        const centerX = (primaryMinX + primaryMaxX) / 2
        const halfWidth = Math.max((primaryMaxX - primaryMinX) / 2, centerX - extraMinX, extraMaxX - centerX)
        minX = centerX - halfWidth
        maxX = centerX + halfWidth
        minY = Math.min(primaryMinY, extraMinY)
        maxY = Math.max(primaryMaxY, extraMaxY)
      }
      const viewBox = `${minX} ${minY} ${maxX - minX} ${maxY - minY}`
      if (board.getAttribute("viewBox") !== viewBox) board.setAttribute("viewBox", viewBox)
    }

    function clear() {
      if (frame) return
      for (const nodes of Object.values(retainedNodes)) nodes.length = 0
      layer.replaceChildren()
    }

    function appendLine(x1, y1, x2, y2, stroke, strokeWidth) {
      const line = drawingNode("line", {
        x1,
        y1,
        x2,
        y2,
        stroke,
        "stroke-width": strokeWidth,
        "stroke-linecap": "square",
      })
      appendNode(line)
    }

    function appendCircle(cx, cy, radius, options = {}) {
      const attributes = {
        cx,
        cy,
        r: radius,
        class: options.className || "board-circle",
        fill: options.fill ?? defaultFill,
      }
      if (typeof options.stroke === "string") attributes.stroke = options.stroke
      if (options.strokeWidth !== undefined) attributes["stroke-width"] = options.strokeWidth
      if (options.boardPoint) {
        attributes["data-board-point"] = "1"
        attributes["data-q"] = options.col
        attributes["data-r"] = options.row
      }
      const circle = drawingNode("circle", attributes)
      if (options.title) {
        const title = circle.firstChild || createNode("title")
        title.textContent = options.title
        if (!title.parentNode) circle.appendChild(title)
      } else if (circle.firstChild) circle.replaceChildren()
      appendNode(circle)
      return circle
    }

    function appendHex(colOrPoint, rowOrOptions = null, maybeOptions = {}) {
      let col = colOrPoint
      let row = rowOrOptions
      let options = maybeOptions
      if (Array.isArray(colOrPoint)) {
        ;[col, row] = colOrPoint
        options = rowOrOptions || {}
      } else if (colOrPoint && typeof colOrPoint === "object") {
        col = colOrPoint.col
        row = colOrPoint.row
        options = rowOrOptions || {}
      }
      const pixel = pointToPixel(col, row)
      const [cx, cy] = pixel
      const attributes = {
        points: hexPolygonPoints(pixel, options.size || hexSize - 1.5),
        class: (options.className || "board-hex") + (options.nextMove ? " next-move" : ""),
        fill: options.fill ?? defaultFill,
        stroke: options.stroke ?? defaultStroke,
        "stroke-width": options.strokeWidth ?? defaultStrokeWidth,
      }
      if (options.boardPoint) {
        attributes["data-board-point"] = "1"
        attributes["data-q"] = col
        attributes["data-r"] = row
      }
      if (options.attributes && typeof options.attributes === "object") {
        for (const [name, value] of Object.entries(options.attributes)) {
          if (value !== null && value !== undefined) { attributes[name] = value }
        }
      }
      const polygon = drawingNode("polygon", attributes)
      if (typeof options.title === "string" && options.title) {
        const title = polygon.firstChild || createNode("title")
        if (title.textContent !== options.title) title.textContent = options.title
        if (!title.parentNode) polygon.appendChild(title)
      } else if (polygon.firstChild) { polygon.replaceChildren() }
      const onClick = typeof options.onClick === "function" ? options.onClick : null
      const previousOnClick = clickHandlers.get(polygon) || null
      if (onClick !== previousOnClick) {
        if (previousOnClick) polygon.removeEventListener("click", previousOnClick)
        if (onClick) polygon.addEventListener("click", onClick)
        clickHandlers.set(polygon, onClick)
      }
      appendNode(polygon)
      return { cx, cy, polygon }
    }

    function appendText(cx, cy, text, className = "cell-text", fill = null) {
      return appendTextAtY(cx, cy + 0.4, text, className, fill)
    }

    function appendTextAtY(cx, y, text, className, fill) {
      const attributes = { class: className, x: cx, y }
      if (typeof fill === "string" && fill) attributes.style = `fill:${fill}`
      const node = drawingNode("text", attributes)
      if (node.textContent !== String(text)) node.textContent = text
      appendNode(node)
      return node
    }

    function appendStackedText(
      cx,
      cy,
      topText,
      bottomText,
      topClassName = "cell-stack-text",
      bottomClassName = "cell-stack-text",
    ) {
      const centerY = cy + 0.4
      const topNode = appendTextAtY(cx, 0, topText, topClassName)
      const bottomNode = appendTextAtY(cx, 0, bottomText, bottomClassName, "rgba(17, 17, 17, 0.82)")
      if (frame) frame.stackedText.push([topNode, bottomNode, centerY])
      else placeStackedText(topNode, bottomNode, stackedTextPositions(topNode, bottomNode, centerY))
    }

    function stackedTextPositions(top, bottom, centerY) {
      const topBox = top.getBBox()
      const bottomBox = bottom.getBBox()
      const topCenterOffset = topBox.y + topBox.height / 2
      const bottomCenterOffset = bottomBox.y + bottomBox.height / 2
      const totalHeight = topBox.height + STACK_TEXT_GAP_PX + bottomBox.height
      const topTargetCenter = centerY - totalHeight / 2 + topBox.height / 2
      const bottomTargetCenter = centerY + totalHeight / 2 - bottomBox.height / 2

      return [topTargetCenter - topCenterOffset, bottomTargetCenter - bottomCenterOffset]
    }

    function placeStackedText(top, bottom, [topY, bottomY]) {
      top.setAttribute("y", String(topY))
      bottom.setAttribute("y", String(bottomY))
      if (frame?.cacheShapes) {
        shapeAttributes.get(top).y = topY
        shapeAttributes.get(bottom).y = bottomY
      }
    }

    return {
      appendCircle,
      appendHex,
      appendLine,
      appendStackedText,
      appendText,
      beginFrame,
      clear,
      endFrame,
      hexCorner,
      pointToPixel,
      setBoardOrientation,
      setHoverTurn,
      setViewBoxFromPoints,
    }
  }

  function createBoardPointerController({
    board,
    pointFromTarget,
    pointFromClientPosition,
    pointsEqual,
    dragDataForPoint,
    onTap,
    onDragStart,
    onDragMove,
    onDrop,
    onCancel,
    pointerDragDistance = 4,
    touchDragDistance = 8,
  }) {
    let active = null

    function releasePointer(pointerId) {
      try {
        if (board.hasPointerCapture(pointerId)) { board.releasePointerCapture(pointerId) }
      } catch (error) {
        if (error?.name !== "NotFoundError") { throw error }
      }
    }

    function cancel({ notify = true } = {}) {
      if (!active) { return }
      const interaction = active
      active = null
      releasePointer(interaction.pointerId)
      if (notify && typeof onCancel === "function") { onCancel(interaction) }
    }

    function handlePointerDown(event) {
      if (active || event.button !== 0 || event.isPrimary === false) { return }
      const point = pointFromTarget(event.target)
      if (point === null) { return }
      active = {
        pointerId: event.pointerId,
        pointerType: event.pointerType,
        startClientX: event.clientX,
        startClientY: event.clientY,
        startPoint: point,
        dragData: dragDataForPoint(point),
        dragging: false,
      }
    }

    function handlePointerMove(event) {
      if (!active || event.pointerId !== active.pointerId) { return }
      if (!active.dragging && active.dragData !== null) {
        const dx = event.clientX - active.startClientX
        const dy = event.clientY - active.startClientY
        const distance = active.pointerType === "touch" ? touchDragDistance : pointerDragDistance
        if (dx * dx + dy * dy >= distance * distance) {
          active.dragging = true
          board.setPointerCapture(event.pointerId)
          onDragStart(active)
        }
      }
      if (active.dragging) { onDragMove(active, pointFromClientPosition(event.clientX, event.clientY)) }
    }

    function handlePointerUp(event) {
      if (!active || event.pointerId !== active.pointerId) { return }
      const interaction = active
      active = null
      releasePointer(event.pointerId)
      if (!interaction.dragging && !onTap) return
      const point = pointFromClientPosition(event.clientX, event.clientY)
      if (interaction.dragging) {
        onDrop(interaction, point)
      } else if (point !== null && pointsEqual(interaction.startPoint, point)) { onTap(interaction.startPoint) }
    }

    function handlePointerCancel(event) {
      if (active && event.pointerId === active.pointerId) { cancel() }
    }

    function handleTouchStart(event) {
      if (active?.pointerType === "touch" || pointFromTarget(event.target) !== null) { event.preventDefault() }
    }

    if (onTap) board.addEventListener("touchstart", handleTouchStart, { passive: false })
    board.addEventListener("pointerdown", handlePointerDown)
    board.addEventListener("lostpointercapture", (event) => {
      if (event.target === board) handlePointerCancel(event)
    })
    window.addEventListener("pointermove", handlePointerMove)
    window.addEventListener("pointerup", handlePointerUp)
    window.addEventListener("pointercancel", handlePointerCancel)
    window.addEventListener("blur", () => cancel())

    return { cancel }
  }

  function legalPrefixLength(moves, good, isLegal) {
    if (good === moves.length || isLegal(moves)) return moves.length
    let bad = moves.length
    while (bad - good > 1) {
      const mid = Math.floor((good + bad) / 2)
      if (isLegal(moves.slice(0, mid))) good = mid
      else bad = mid
    }
    return good
  }

  function installLineDrag(board, drop) {
    let ghost = null
    let source = null

    function clear() {
      board.classList.remove("dragging")
      source?.classList.remove("drag-source")
      source = null
      ghost?.remove()
      ghost = null
    }

    return createBoardPointerController({
      board,
      pointFromTarget: (target) => target.closest(".board-drag-hit"),
      pointFromClientPosition(x, y) {
        const hit = document.elementFromPoint(x, y)?.closest("[data-board-point]")
        return hit && board.contains(hit) && !hit.dataset.ply ? hit : null
      },
      dragDataForPoint: (hit) => Number(hit.dataset.ply) - 1,
      onDragStart({ startPoint }) {
        source = startPoint.nextElementSibling
        source.classList.add("drag-source")
        board.classList.add("dragging")
        ghost = source.cloneNode(false)
        ghost.setAttribute("class", "board-ghost")
        board.appendChild(ghost)
      },
      onDragMove(_, hit) {
        if (hit) ghost.setAttribute("points", hit.nextElementSibling.getAttribute("points"))
        ghost.style.display = hit ? "" : "none"
      },
      onDrop({ dragData }, hit) {
        clear()
        if (hit) drop(dragData, Number(hit.dataset.q), Number(hit.dataset.r))
      },
      onCancel: clear,
    })
  }

  function createLineNavigator({ state, parseLine, formatLine, sanitizeLine, setHashFromLine, render, board, moveForDrop }) {
    const undo = []
    const redo = []
    let syncList = null

    function snapshot() { return { moves: state.moves, cursor: state.cursor } }

    function applyLine({ moves, cursor }) {
      state.moves = moves
      syncList = null
      select(cursor)
    }

    function edit(moves, cursor) {
      if (cursor === state.cursor && formatLine(moves) === formatLine(state.moves)) { return }
      undo.push(snapshot())
      redo.length = 0
      applyLine({ moves, cursor })
    }

    function restore(source, destination) {
      if (!source.length) { return }
      drag.cancel()
      destination.push(snapshot())
      applyLine(source.pop())
    }

    const drag = installLineDrag(board, (index, col, row) => {
      const moves = state.moves.slice()
      moves[index] = moveForDrop(index, col, row)
      moves.length = legalPrefixLength(moves, state.cursor, (prefix) => sanitizeLine(formatLine(prefix)))
      edit(moves, state.cursor)
    })

    function resetLineHistory(line, fullLine = line) {
      undo.length = 0
      redo.length = 0
      const past = parseLine(line)
      const all = line === fullLine ? past : parseLine(fullLine)
      state.moves = formatLine(all.slice(0, past.length)) === line ? all : past
      state.cursor = past.length
      state.currentLine = line
      syncList = null
    }

    function refresh() {
      if (state.loading) {
        // Cancel a pending switch only if the displayed board already has data.
        const generation = ++state.viewGeneration
        if (state.data) { cancelDataLoad(state) }
        else {
          state.loading.promise.then(() => {
            if (generation === state.viewGeneration) { render() }
          })
        }
      }
      setHashFromLine(state.currentLine)
      render()
    }

    function select(index) {
      if (index < 0 || index > state.moves.length) { return false }
      state.cursor = index
      state.currentLine = formatLine(state.moves.slice(0, index))
      refresh()
      return true
    }

    function jumpToLine(line) {
      resetLineHistory(sanitizeLine(line))
      refresh()
    }

    function goToLine(line) {
      const next = state.cursor + 1
      if (next <= state.moves.length && formatLine(state.moves.slice(0, next)) === line) { select(next) }
      else {
        const moves = parseLine(sanitizeLine(line))
        edit(moves, moves.length)
      }
    }

    function deleteFromCursor() {
      if (!state.moves.length) { return }
      const end = Math.min(state.cursor, state.moves.length - 1)
      edit(state.moves.slice(0, end), end)
    }

    function renderLineMoveList(container, moveText = String) {
      if (syncList) {
        syncList(state.cursor)
        return
      }
      const parts = state.moves.map((move, i) => ({ text: moveText(move), isFuture: i >= state.cursor, line: i + 1 }))
      syncList = renderMoveList({ container, parts, currentMoveCount: state.cursor, activateLine: select })
    }

    const navigation = {
      edits: {
        undo: () => restore(undo, redo),
        redo: () => restore(redo, undo),
        canUndo: () => undo.length > 0,
        canRedo: () => redo.length > 0,
        deleteFromCursor,
      },
      newGame: () => jumpToLine(""),
      canDelete: () => state.moves.length > 0,
      deleteFromCursor,
      takeBackLastMove() {
        if (state.cursor < state.moves.length) { select(state.cursor - 1) }
        else { deleteFromCursor() }
      },
      goFirst: () => select(0),
      goLast: () => select(state.moves.length),
      goNext: () => select(state.cursor + 1),
      goPrevious: () => select(state.cursor - 1),
    }
    return {
      navigation,
      cancelDrag: drag.cancel,
      goToLine,
      jumpToLine,
      renderLineMoveList,
      resetLineHistory,
    }
  }

  installRelatedMenu()

  window.HexStudyUI = {
    bitmapRankBefore,
    bitmapRankCheckpoints,
    copyButtonText,
    createKeyedDataLoader,
    createBoardPointerController,
    createBoardSizeStep,
    createLineNavigator,
    createModeButtonGroup,
    createSvgTools,
    decodeLocationHash,
    closeHashBlock,
    decodeOptionalThousandths,
    decodeThousandths,
    downloadBoardPng,
    fetchStudyBundle,
    formatVisits,
    formatSubtreeCount,
    handlePageButtonClick,
    handleStandardKeydown,
    hexWorldUrlWithCursor,
    analysisHeatFill,
    analysisOverlayFill,
    renderAnalysisPv,
    installBoardSizeStepper,
    installHoldButton,
    installLineInput,
    installBoardShortcuts,
    installEditorHelp,
    installEditShortcuts,
    installMoveNavigation,
    installPositionClipboard,
    pastedPosition,
    pastedHexPosition,
    installSelectorTaps,
    legalPrefixLength,
    lerpRgb,
    createMetricGrid,
    metricHeatFill,
    navButtonDisabled,
    percentText,
    readAsciiMagic,
    readBitplaneValue,
    readUvarintAt,
    replaceHash,
    renderBoardLinks,
    renderMoveList,
    rgbText,
    safeFileStem,
    scrollChildIntoView,
    setButtonDisabled,
    setCopyButtonValue,
    setNavButtonDisabled,
    setSvgViewBoxFromPixels,
    setTurnStatus,
    shouldIgnoreGlobalKeydown,
    stoneTextColor,
    syncPressedButtonGroup,
    THEME,
    turnRgbaText,
  }
})()
