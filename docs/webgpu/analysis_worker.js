import { ModelReadError, readModel } from "./model.js"
import { ModelDownload } from "./model_download.js"
import { Network, Fp16CnnMemoryError, waitForGpu } from "./network.js"
import {
  GAME_OVER, replayBatchStates, resultFromLogits, stateFromPosition, terminalSearchReport, terminalValue,
} from "./search.js"
import { cachedSearchReport, searchSession, trimSearchCache } from "./search_cache.js"

let network = null
let loadedModel = null
let float32Retry = null
let desired = null
let task = null
let loading = null
let download = null
let requestId = 0
let networkOwner = null
const searches = new Map()
const REPORT_INTERVAL_MS = 250
const yieldChannel = new MessageChannel()

function yieldToRequests() {
  return new Promise(resolve => {
    yieldChannel.port1.onmessage = resolve
    yieldChannel.port2.postMessage(null)
  })
}

function send(type, fields = {}) { self.postMessage({ type, id: requestId, ...fields }) }

function sendLoading() {
  const { model, percent } = loading
  send("loading", { model, percent })
}

function sendReady(model) {
  send("ready", { model, runtime: network.runtime, runtimeHelp: network.runtimeHelp })
}

function disposeNetwork() {
  networkOwner = null
  network.destroy()
  network = null
  loadedModel = null
  searches.clear()
}

async function requestAdapter(signal) {
  const adapter = await navigator.gpu?.requestAdapter()
  signal.throwIfAborted()
  if (!adapter) throw new Error("No WebGPU adapter is available on this device.")
  return adapter
}

async function load() {
  const { model: modelName, position: { game } } = desired
  const forceFloat32 = float32Retry === modelName
  const abort = new AbortController()
  const { signal } = abort
  const archive = download ??= new ModelDownload(modelName)
  const loadState = { model: modelName, abort, percent: archive.percent }
  loading = loadState
  let progressTimer
  let nextProgressAt = performance.now() + REPORT_INTERVAL_MS
  function reportProgress() {
    clearTimeout(progressTimer)
    progressTimer = undefined
    if (signal.aborted) return
    nextProgressAt = performance.now() + REPORT_INTERVAL_MS
    sendLoading()
  }
  function updateProgress(percent) {
    if (signal.aborted || percent === loadState.percent) return
    loadState.percent = percent
    if (percent === 100) {
      reportProgress()
    } else if (progressTimer === undefined) {
      const wait = nextProgressAt - performance.now()
      if (wait <= 0) reportProgress()
      else progressTimer = setTimeout(reportProgress, Math.ceil(wait))
    }
  }
  try {
    if (!("gpu" in navigator)) throw new Error("Analysis needs a browser with WebGPU support.")
    sendLoading()
    // Start HTTP before WebGPU can wait synchronously for the GPU process.
    const [model, adapter] = await waitForGpu(Promise.all([
      archive.stream(signal, updateProgress).then(stream => readModel(stream, signal)),
      requestAdapter(signal),
    ]), signal)
    signal.throwIfAborted()
    const owner = {}
    networkOwner = owner
    const prepared = await Network.create(adapter, model, (error) => {
      if (networkOwner !== owner || signal.aborted) return
      networkOwner = null
      network?.retire()
      desired = null
      float32Retry = null
      download = null
      if (loading?.abort === abort) abort.abort(error)
      send("error", { model: modelName, fatal: true, message: error.message || String(error) })
      pump()
    }, game, desired.position.boardSize, signal, forceFloat32)
    if (signal.aborted) {
      prepared.destroy()
      return
    }
    network = prepared
    loadedModel = modelName
    float32Retry = null
    download = null
    sendReady(modelName)
  } catch (error) {
    if (!forceFloat32 && error instanceof Fp16CnnMemoryError && download === archive) {
      // GPU error scopes can report an allocation failure after Stop.
      float32Retry = modelName
    } else if (!signal.aborted && error instanceof ModelReadError && download === archive && !archive.reload) {
      download = new ModelDownload(modelName, true)
    } else if (!signal.aborted) {
      float32Retry = null
      download = null
      desired = null
      send("error", { model: modelName, fatal: true, message: error.message || String(error) })
    }
  } finally {
    clearTimeout(progressTimer)
    if (!network) {
      networkOwner = null
      abort.abort()
      if (download === archive && !archive.canResume) download = null
    }
    if (download !== archive) archive.discard()
    loading = null
    pump()
  }
}

function pump() {
  // Work using the network must unwind before releasing its device or cached searches.
  if (task || loading) return
  if (network && !networkOwner) disposeNetwork()
  if (!desired) return
  if (!network) {
    void load()
    return
  }
  task = (async () => {
    while (desired && networkOwner) {
      const request = desired
      try {
        if (request.type === "batch") {
          await runBatch(request)
          continue
        }
        if (request.type === "restore") {
          const report = cachedSearchReport(searches, request.position, network, request.wideRootNoise, request.memoryLimit)
          if (report) send("cached-result", { id: request.id, ...report, reportedAt: performance.now() })
          else send("cache-miss", { id: request.id })
          desired = null
          continue
        }
        const { search, key } = searchSession(searches, request.position, network, request.wideRootNoise)
        search.memoryLimit = request.memoryLimit
        const report = search.report()
        send("result", {
          id: request.id, ...report, reportedAt: performance.now(), finishedReason: report.terminal ? GAME_OVER : null,
        })
        if (report.terminal) {
          desired = null
          continue
        }
        search.wideRootNoise = request.wideRootNoise
        trimSearchCache(searches, key)
        let lastReport = -Infinity
        let sentChildVisit = search.root.visits > 1
        while (desired === request) {
          const evaluated = await search.step(() => desired !== request)
          if (desired !== request) break
          const now = performance.now()
          const reason = search.finishedReason
          const done = reason !== null
          const reportDue = now - lastReport >= REPORT_INTERVAL_MS || done
          const hasChildVisit = search.root.visits > 1
          if (reportDue || (!sentChildVisit && hasChildVisit)) {
            const report = search.report()
            if (reportDue) trimSearchCache(searches, key)
            send("result", {
              id: request.id, ...report, reportedAt: performance.now(), finishedReason: reason, early: !reportDue,
            })
            sentChildVisit ||= hasChildVisit
            if (reportDue) lastReport = now
          }
          if (done) {
            desired = null
            break
          }
          // Terminal-only traversals need a task boundary to receive Stop or
          // a new position. Repeated zero-delay timers are clamped to 4 ms.
          if (!evaluated) await yieldToRequests()
        }
      } catch (error) {
        if (desired === request) {
          if (error instanceof Fp16CnnMemoryError) {
            float32Retry = loadedModel
            disposeNetwork()
          } else {
            desired = null
            send("error", { id: request.id, fatal: false, message: error.message || String(error) })
          }
        }
      }
    }
  })().finally(() => {
    task = null
    pump()
  })
}

async function runBatch(request) {
  const { game, boardSize } = request.position
  const { moves, plies } = request
  const cancelled = () => desired !== request
  // Amortize the temporary graph across long Batch runs.
  let useWide = network.largeCNN && network.half &&
    boardSize >= 14 && plies.length >= 64
  let graph = await network.prepare(boardSize)
  const batchSize = graph.batchSize
  try {
    const advance = replayBatchStates(game, boardSize, moves)
    for (let start = request.completedPlies ?? 0; start < plies.length;) {
      if (cancelled()) return
      const rows = [], states = []
      const count = start > 0 && useWide ? 2 * batchSize : batchSize
      const end = Math.min(plies.length, start + count)
      for (let offset = start; offset < end; offset++) {
        const ply = plies[offset]
        const state = advance(ply)
        const terminal = terminalValue(state, game, false)
        const index = states.length
        if (terminal === null) states.push({ ...state, board: state.board.slice() })
        rows.push({ ply, terminal, index })
      }
      if (useWide && states.length > batchSize && !graph.largeBatch) {
        graph = await network.prepareWideBatch(boardSize)
        useWide = graph.largeBatch
        if (cancelled()) return
      }
      const values = states.length
        ? graph.largeBatch
          ? await graph.evaluate(states, true, states.length > batchSize ? cancelled : null)
          : await network.evaluateValues(states, cancelled)
        : []
      if (cancelled()) return
      const results = rows.map(({ ply, terminal, index }) => {
        const { value, drawrate } =
          terminal === null
            ? resultFromLogits(values[index])
            : { value: terminal, drawrate: Number(terminal === 0) }
        const winrate = (1 + value) / 2
        return {
          ply,
          visits: 1,
          redWinrate: ply % 2 === 0 ? winrate : 1 - winrate,
          ...(game === "yavalath" ? { drawrate } : {}),
        }
      })
      send("batch-result", { id: request.id, results, nextPly: plies[end] ?? moves.length + 1 })
      // A precision retry can follow a later graph allocation. Resume after the published rows.
      request.completedPlies = end
      start = end
      if (!states.length) await new Promise((resolve) => setTimeout(resolve, 0))
    }
  } finally {
    // The next evaluation builds the graph at its ordinary width.
    if (graph.largeBatch) network.releaseGraph()
  }
  if (cancelled()) return
  desired = null
  send("batch-finished", { id: request.id })
}

self.onmessage = ({ data }) => {
  requestId = data.id
  if (float32Retry && float32Retry !== data.model) float32Retry = null
  if (download && download.model !== data.model) download = null
  if (network && loadedModel !== data.model) {
    networkOwner = null
    network.retire()
  }
  if (data.type === "restore") {
    desired = networkOwner && network ? data : null
    if (!desired) send("cache-miss")
  } else if (data.type === "start" || data.type === "batch") {
    desired = data
    if (!(network && networkOwner) && data.type === "start") {
      try {
        const terminal = terminalValue(stateFromPosition(data.position), data.position.game, false)
        if (terminal !== null) {
          desired = null
          send("result", { ...terminalSearchReport(terminal, 1), reportedAt: performance.now(), finishedReason: GAME_OVER })
        }
      } catch (error) {
        desired = null
        send("error", { fatal: false, message: error.message || String(error) })
      }
    }
    if (networkOwner && network) sendReady(data.model)
  } else if (data.type === "stop") {
    desired = null
    if (data.clear) searches.clear()
  }
  if (loading) {
    if (loading.model !== desired?.model) loading.abort.abort()
    // A newer position can continue the same load under its own request ID.
    else if (!loading.abort.signal.aborted) sendLoading()
  }
  pump()
}
