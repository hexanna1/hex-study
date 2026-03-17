import { ModelReadError } from "./model.js"

const INFLATE_CHUNK_BYTES = 256 * 1024

function identityEncoding(response) {
  const encoding = response.headers.get("Content-Encoding")
  return !encoding || encoding.toLowerCase() === "identity"
}

function rangeTotal(response, url, { representationURL, received, total, etag }) {
  if (response?.status !== 206 || !identityEncoding(response)) return 0
  if ((response.url || url.href) !== representationURL || response.headers.get("ETag") !== etag) return 0
  const range = /^bytes (\d+)-(\d+)\/(\d+)$/i.exec(response.headers.get("Content-Range"))
  if (!range) return 0
  const [, first, last, size] = range.map(Number)
  if (!Number.isSafeInteger(size) || first !== received || last < first ||
      last + 1 !== size || (total && total !== size)) return 0
  const length = response.headers.get("Content-Length")
  if (length !== null && Number(length) !== size - first) return 0
  return size
}

export class ModelDownload {
  chunks = []
  received = 0
  total = 0
  etag = null
  representationURL = ""
  complete = false

  constructor(model, reload = false) {
    this.model = model
    this.reload = reload
  }

  get percent() {
    if (this.complete) return 100
    return this.received && this.total ? Math.min(99, Math.floor(100 * this.received / this.total)) : null
  }

  get hasAllBytes() {
    return this.complete || (this.total > 0 && this.received === this.total)
  }

  get canResume() {
    return this.hasAllBytes || (this.received > 0 && this.etag !== null)
  }

  discard() {
    this.chunks.length = 0
    this.received = 0
    this.total = 0
    this.etag = null
    this.representationURL = ""
    this.complete = false
  }

  async openBody(signal, reportProgress) {
    const url = new URL(`./models/${this.model}.q7.gz`, import.meta.url)
    let response
    if (this.received && this.etag) {
      response = await fetch(url, {
        signal, cache: "no-store",
        headers: { Range: `bytes=${this.received}-`, "If-Range": this.etag },
      }).catch(() => null)
      signal.throwIfAborted()
      const total = rangeTotal(response, url, this)
      if (total && response.body) {
        this.total = total
        return response.body
      }
      if (response?.status !== 200) {
        // A request that failed before headers leaves the prefix eligible for a later retry.
        if (response) this.discard()
        reportProgress(null)
        await response?.body?.cancel().catch(() => {})
        signal.throwIfAborted()
        response = null
      }
    }
    // A full response replaces the saved prefix, including when the model changed at its URL.
    response ??= await fetch(url, { signal, cache: this.reload ? "reload" : "default" })
    signal.throwIfAborted()
    if (response.status !== 200) {
      // A cached missing-file response can outlive the origin's recovery.
      const ResponseError = response.status === 404 || response.status === 410 ? ModelReadError : Error
      throw new ResponseError("The analysis model could not be loaded. Try Start again.")
    }
    const body = response.body
    if (!body) throw new ModelReadError("The analysis model could not be loaded. Try Start again.")
    this.discard()
    this.representationURL = response.url || url.href
    if (identityEncoding(response)) {
      const length = Number(response.headers.get("Content-Length"))
      const etag = response.headers.get("ETag")
      this.total = Number.isSafeInteger(length) && length > 0 ? length : 0
      this.etag = etag?.startsWith('"') ? etag : null
    }
    return body
  }

  async stream(signal, reportProgress) {
    const body = this.hasAllBytes
      ? new ReadableStream({ start(controller) { controller.close() } })
      : await this.openBody(signal, reportProgress)
    signal.throwIfAborted()
    reportProgress(this.percent)
    return body.pipeThrough(new TransformStream({
      start: (controller) => {
        // Replay saved bytes to the decoder before the response body.
        for (const chunk of this.chunks) controller.enqueue(chunk)
      },
      transform: (chunk, controller) => {
        signal.throwIfAborted()
        // A cache hit can deliver the whole archive in one chunk.
        for (let offset = 0; offset < chunk.byteLength; offset += INFLATE_CHUNK_BYTES) {
          const part = chunk.byteLength <= INFLATE_CHUNK_BYTES ? chunk : chunk.subarray(offset, offset + INFLATE_CHUNK_BYTES)
          this.chunks.push(part)
          this.received += part.byteLength
          controller.enqueue(part)
        }
        reportProgress(this.percent)
      },
      flush: () => {
        signal.throwIfAborted()
        if (this.total && this.received !== this.total) throw new Error("The analysis model is incomplete.")
        this.complete = true
        reportProgress(100)
      },
    }), { signal })
  }
}
