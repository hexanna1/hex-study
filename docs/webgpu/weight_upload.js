import { toHalf } from "./precision.js"
import { tensorScratch } from "./tensor_scratch.js"
import { isWinogradLayer, WINOGRAD_COEFFICIENTS } from "./winograd_kernels.js"
import { createWinogradFilter, transformWinogradWeights } from "./winograd_filters.js"

export function mappedBuffer(device, size, usage, fill) {
  let buffer
  try {
    buffer = device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage, mappedAtCreation: true })
  } catch (error) {
    // The size is aligned. Failure to allocate the initial mapping throws synchronously.
    if (error instanceof RangeError) throw new GPUOutOfMemoryError(error.message)
    throw error
  }
  try {
    fill(buffer.getMappedRange())
    buffer.unmap()
    return buffer
  } catch (error) {
    buffer.destroy()
    throw error
  }
}

function fillData(range, data, half) {
  if (!half) {
    new Uint8Array(range).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength))
  } else if (typeof Float16Array === "function") {
    new Float16Array(range, 0, data.length).set(data)
  } else {
    toHalf(data, new Uint16Array(range, 0, data.length))
  }
}

export function bufferWithData(device, data, usage, half = false) {
  return mappedBuffer(device, data.length * (half ? 2 : data.BYTES_PER_ELEMENT), usage, (range) => {
    fillData(range, data, half)
  })
}

// Pack each group into one mapped buffer as the archive arrives. The inputs
// are temporary and each layer writes directly to its own inference buffer.
async function prepareUploadBatch(device, code, paramBytes = 0, maxLayers = 12) {
  device.pushErrorScope("validation")
  let pipeline
  try {
    pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code }), entryPoint: "main" },
    }).catch(() => null)
  } finally {
    await device.popErrorScope()
  }
  if (!pipeline) return null
  const layout = pipeline.getBindGroupLayout(0)
  const storageAlignment = device.limits.minStorageBufferOffsetAlignment
  const alignment = paramBytes
    ? Math.max(storageAlignment, device.limits.minUniformBufferOffsetAlignment)
    : storageAlignment
  const sourceStart = Math.ceil(paramBytes / storageAlignment) * storageAlignment
  const usage = GPUBufferUsage.STORAGE | (paramBytes ? GPUBufferUsage.UNIFORM : 0)
  const batchLimit = 4 * 1024 * 1024
  const dispatches = []
  let staging = new Uint8Array(0)
  let used = 0

  function submit(source, layers) {
    try {
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      for (const { offset, size, output, groups } of layers) {
        const entries = [
          { binding: 0, resource: { buffer: source, offset: offset + sourceStart, size } },
          { binding: 1, resource: { buffer: output } },
        ]
        if (paramBytes) entries.push({ binding: 2, resource: { buffer: source, offset, size: paramBytes } })
        pass.setBindGroup(0, device.createBindGroup({ layout, entries }))
        pass.dispatchWorkgroups(groups)
      }
      pass.end()
      device.queue.submit([encoder.finish()])
    } finally {
      source.destroy()
    }
  }

  function flush() {
    if (!dispatches.length) return
    const source = mappedBuffer(device, used, usage, (range) => {
      new Uint8Array(range).set(staging.subarray(0, used))
    })
    submit(source, dispatches)
    dispatches.length = 0
    used = 0
  }

  function stage(size, output, groups, fill, params) {
    let offset = Math.ceil(used / alignment) * alignment
    const length = sourceStart + size
    const write = (range) => {
      if (paramBytes) new Uint32Array(range, offset, paramBytes / 4).set(params)
      fill(range, offset + sourceStart)
    }
    if (offset + length > batchLimit) {
      flush()
      offset = 0
      if (length > batchLimit) {
        const source = mappedBuffer(device, length, usage, write)
        submit(source, [{ offset, size, output, groups }])
        return
      }
    }
    const end = offset + length
    if (staging.length < end) {
      const larger = new Uint8Array(Math.min(batchLimit, Math.max(end, staging.length * 2)))
      larger.set(staging.subarray(0, used))
      staging = larger
    }
    write(staging.buffer)
    dispatches.push({ offset, size, output, groups })
    used = end
    if (dispatches.length === maxLayers) flush()
  }

  return { stage, flush }
}

// Four packed words per invocation share one aligned scale lookup.
const HALF_UPLOAD_SHADER = `enable f16;
@group(0) @binding(0) var<storage, read> input: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f16>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let groups = input[0].x;
  if (id.x >= groups) { return; }
  let code = vec4<i32>(input[1u + id.x]);
  let scales = 1u + groups + id.x % input[0].y * 4u;
  for (var i = 0u; i < 4u; i++) {
    let word = code[i];
    let decoded = vec4<f32>(
      f32(extractBits(word, 0u, 8u)), f32(extractBits(word, 8u, 8u)),
      f32(extractBits(word, 16u, 8u)), f32(extractBits(word, 24u, 8u)),
    ) * bitcast<vec4<f32>>(input[scales + i]);
    output[id.x * 4u + i] = vec4<f16>(decoded);
  }
}
`

export async function prepareHalfUpload(device) {
  const batch = await prepareUploadBatch(device, HALF_UPLOAD_SHADER)
  if (!batch) return null
  function encode({ codes, scales }) {
    const size = codes.length * Uint16Array.BYTES_PER_ELEMENT
    const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE })
    try {
      const scaleOffset = 16 + codes.length
      batch.stage(scaleOffset + scales.byteLength, output, Math.ceil(codes.length / 1024), (range, offset) => {
        new Uint32Array(range, offset, 2).set([codes.length / 16, scales.length / 16])
        new Int8Array(range, offset + 16, codes.length).set(codes)
        new Float32Array(range, offset + scaleOffset, scales.length).set(scales)
      })
      return output
    } catch (error) {
      output.destroy()
      throw error
    }
  }
  return { encode, flush: batch.flush }
}

async function prepareCnnUpload(device) {
  const batch = await prepareUploadBatch(device, createWinogradFilter(true).code, 3 * Uint32Array.BYTES_PER_ELEMENT, 24)
  if (!batch) return null
  function encode({ codes, scales }, winograd = false) {
    const taps = winograd ? 9 : 1
    const filters = codes.length / taps
    const output = device.createBuffer({
      size: filters * (winograd ? WINOGRAD_COEFFICIENTS : 1) * Uint16Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE,
    })
    try {
      const shape = [filters / 4, scales.length / 4, taps]
      batch.stage(codes.byteLength + scales.byteLength, output, Math.ceil(filters / (4 * 64)), (range, offset) => {
        new Int8Array(range, offset, codes.length).set(codes)
        new Float32Array(range, offset + codes.length, scales.length).set(scales)
      }, shape)
      return output
    } catch (error) {
      output.destroy()
      throw error
    }
  }
  return { encode, flush: batch.flush }
}

export async function uploadModel(engine, archive, signal, halfUpload) {
  const { model, half, device } = engine
  const scratch = tensorScratch()
  const cnnUpload = half && !model.transformer ? await prepareCnnUpload(device) : null
  const quantizedUpload = halfUpload ?? cnnUpload
  const channelAlignment = model.transformer ? 16 : 4
  function writeWeights(size, fill) {
    // Small writes avoid a synchronous mapping without staging large tensors.
    const usage = GPUBufferUsage.STORAGE
    if (size > 4096) return mappedBuffer(device, size, usage, fill)
    const aligned = Math.max(4, Math.ceil(size / 4) * 4)
    const data = scratch("upload", Uint8Array, aligned)
    fill(data.buffer)
    data.fill(0, size)
    const buffer = device.createBuffer({ size: aligned, usage: usage | GPUBufferUsage.COPY_DST })
    try {
      device.queue.writeBuffer(buffer, 0, data)
      return buffer
    } catch (error) {
      buffer.destroy()
      throw error
    }
  }
  let nextYield = performance.now() + 32
  const upload = async (object) => {
    // Yield to worker messages even when the entire download is buffered.
    if (performance.now() >= nextYield) {
      await new Promise((resolve) => setTimeout(resolve, 0))
      signal.throwIfAborted()
      nextYield = performance.now() + 32
    }
    const winograd = !model.transformer && isWinogradLayer(object)
    const quantized = object.weights?.type === "q7"
    const pointwise = object.ky === 1 && object.kx === 1 && object.input % 4 === 0 && object.output % 4 === 0
    const compact = !half && !model.transformer && quantized && (winograd || pointwise)
    if (compact) {
      const { codes, scales } = await archive.quantizedTensor(object.weights)
      const scale = winograd ? 0.25 : 1
      const buffer = writeWeights(codes.byteLength + scales.byteLength, (range) => {
        new Int8Array(range, 0, codes.length).set(codes)
        const outputScales = new Float32Array(range, codes.byteLength, scales.length)
        for (let i = 0; i < scales.length; i++) outputScales[i] = scales[i] * scale
      })
      engine.weights.push(buffer)
      if (winograd) {
        object.winograd = { buffer }
        delete object.weights
      } else object.weights = { buffer, compact: true }
      return
    }
    if (cnnUpload && winograd && quantized) {
      const buffer = cnnUpload.encode(await archive.quantizedTensor(object.weights), true)
      engine.weights.push(buffer)
      object.winograd = { buffer }
      delete object.weights
      return
    }
    if (half && winograd && object.weights?.type) object.weights = await archive.decodeTensor(object.weights)
    if (half && winograd && object.weights instanceof Float32Array) {
      const count = WINOGRAD_COEFFICIENTS * object.input * object.output
      const buffer = mappedBuffer(device, count * 2, GPUBufferUsage.STORAGE, (range) => {
        const values = typeof Float16Array === "function" ? new Float16Array(range) : null
        const bits = values ? null : new Uint16Array(range)
        transformWinogradWeights(object, scratch, (data, offset) => {
          if (values) values.set(data, offset)
          else toHalf(data, bits.subarray(offset, offset + data.length))
        })
      })
      engine.weights.push(buffer)
      object.winograd = { buffer }
      delete object.weights
      return
    }
    for (let [key, value] of Object.entries(object)) {
      if (key === "biasInput" || key === "biasOutput") {
        value.weights = (await archive.decodeTensor(value.weights)).slice()
        continue
      }
      if (key === "ropeFreqs") {
        object[key] = (await archive.decodeTensor(value)).slice()
        continue
      }
      const storeHalf = half && object.kind !== "rms"
      if (quantizedUpload && storeHalf && value?.type === "q7" && value.length >= 4096 && value.channels % channelAlignment === 0) {
        const buffer = quantizedUpload.encode(await archive.quantizedTensor(value))
        engine.weights.push(buffer)
        object[key] = { buffer }
        continue
      }
      const WeightArray = storeHalf ? globalThis.Float16Array : Float32Array
      if (value?.type === "q7" && WeightArray) {
        const quantized = await archive.quantizedTensor(value)
        const bytes = WeightArray.BYTES_PER_ELEMENT * value.length
        const buffer = writeWeights(bytes, (range) => {
          archive.dequantize(quantized, new WeightArray(range, 0, value.length))
        })
        engine.weights.push(buffer)
        object[key] = { buffer }
        continue
      }
      if (value?.type) object[key] = value = await archive.decodeTensor(value)
      if (value instanceof Float32Array) {
        const bytes = value.length * (storeHalf ? 2 : value.BYTES_PER_ELEMENT)
        const buffer = writeWeights(bytes, (range) => fillData(range, value, storeHalf))
        engine.weights.push(buffer)
        object[key] = { buffer }
      } else if (value && typeof value === "object") await upload(value)
    }
  }
  signal.throwIfAborted()
  await upload(model)
  quantizedUpload?.flush()
}
