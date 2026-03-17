(() => {
  const { parseCompactCursorHash, parseMoves } = window.HexPosition
  const { decodeLocationHash } = window.HexStudyUI
  const coordinateSelector = "[data-move-color], [data-lesson-cell]"

  function initializeLesson(lesson) {
    const position = lesson.dataset.lessonPosition
    const { boardSize, line } = parseCompactCursorHash(position)
    lesson.querySelector("[data-lesson-link]").href = `./hex.html#${position}`
    const board = window.HexLessonBoard.create({
      svg: lesson.querySelector("[data-lesson-board]"),
      size: boardSize,
      moves: parseMoves(line),
      evaluations: window.HexLessonEvaluations?.[lesson.dataset.evaluations],
    })
    const turn = lesson.querySelector("[data-lesson-turn]")
    turn.dataset.lessonTurn = board.toPlay
    turn.textContent = board.toPlay === "red" ? "Red" : "Blue"

    const references = new Map()
    for (const button of lesson.querySelectorAll("[data-move-color]")) {
      const bullet = button.closest("li")
      if (!references.has(bullet)) {
        references.set(bullet, [])
        bullet.classList.add("lesson-highlightable")
      }
      const reference = { move: button.textContent.trim(), color: button.dataset.moveColor }
      references.get(bullet).push(reference)
      references.set(button, [reference])
      button.setAttribute("aria-pressed", "false")
    }

    let hovered = null
    let selected = null
    let displayed = null
    function updateHighlight() {
      const next = hovered ?? selected
      if (next === displayed) return
      displayed = next
      if (next?.hasAttribute("data-lesson-cell")) {
        board.highlight([{ move: next.dataset.lessonCell, color: next.dataset.lessonCellColor }])
      } else {
        board.highlight(references.get(next) ?? [])
      }
    }

    function preview(target) {
      const coordinate = target?.closest?.(coordinateSelector)
      hovered = coordinate && lesson.contains(coordinate) ? coordinate : null
      updateHighlight()
    }

    function markSelection(target, active) {
      if (!target) return
      target.classList.toggle("is-selected", active)
      if (target.hasAttribute("data-move-color")) target.setAttribute("aria-pressed", String(active))
    }

    lesson.addEventListener("pointerover", (event) => {
      if (event.pointerType !== "touch") preview(event.target)
    })
    lesson.addEventListener("pointerout", (event) => {
      if (event.pointerType !== "touch") preview(event.relatedTarget)
    })
    lesson.addEventListener("click", (event) => {
      if (event.target.closest("a")) return
      const coordinate = event.target.closest("[data-move-color]")
      const target = coordinate ?? event.target.closest(".lesson-bullet-text")?.parentElement ?? event.target
      if (!references.has(target) || (!coordinate && window.getSelection()?.isCollapsed === false)) return
      if (hovered !== target || event.detail === 0 || event.pointerType === "touch") hovered = null
      markSelection(selected, false)
      selected = selected === target ? null : target
      markSelection(selected, true)
      updateHighlight()
    })

    return () => preview(null)
  }

  const navigation = document.getElementById("lesson-navigation")
  const permalink = navigation.querySelector(".lesson-permalink")
  const picker = document.getElementById("lesson-picker")
  const pickerToggle = picker.querySelector(".related-menu-toggle")
  const pickerLinks = picker.querySelector(".related-menu-links")
  const lessons = new Map()
  for (const lesson of document.querySelectorAll("[data-lesson-id]")) {
    const id = lesson.dataset.lessonId
    const heading = lesson.querySelector(".lesson-heading")
    const link = document.createElement("a")
    link.href = `#${id}`
    link.textContent = heading.querySelector("h2").textContent.trim()
    lessons.set(id, { lesson, heading, link, clearPreview: null })
    lesson.hidden = true
  }
  const hasPicker = lessons.size > 1
  navigation.hidden = !hasPicker

  const firstEntry = lessons.values().next().value
  let activeEntry = null

  function showLessonFromHash() {
    const entry = lessons.get(decodeLocationHash()) ?? firstEntry
    if (entry === activeEntry) return
    const { lesson, heading, link } = entry
    permalink.href = link.getAttribute("href")

    if (hasPicker) {
      const restoreFocus = pickerLinks.contains(document.activeElement)
      pickerToggle.textContent = link.textContent
      pickerLinks.replaceChildren(...[...lessons.values()].filter((other) => other !== entry).map((other) => other.link))
      pickerLinks.hidden = true
      pickerToggle.setAttribute("aria-expanded", "false")
      if (restoreFocus) pickerToggle.focus()
      heading.hidden = true
    } else {
      heading.append(permalink)
    }

    if (activeEntry) {
      activeEntry.clearPreview()
      activeEntry.lesson.hidden = true
    }
    lesson.hidden = false
    entry.clearPreview ??= initializeLesson(lesson)
    activeEntry = entry
  }

  window.addEventListener("hashchange", showLessonFromHash)
  showLessonFromHash()
})()
