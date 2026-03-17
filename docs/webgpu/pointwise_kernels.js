import { DIRECT_ROWS, DIRECT_TILE_ROWS, directProducts, kernel, READ, WRITE } from "./kernel.js"
import { activationCases } from "./kernels.js"

export const POINTWISE_ROWS_FOR_WIDE_TILE = 2048

export function pointwiseTiles(half, transformer) {
  if (!transformer) {
    return half
      ? [{ points: DIRECT_TILE_ROWS, columns: 32, rows: DIRECT_ROWS, direct: true }]
      : [{ points: 32, columns: 32, rows: 4 }]
  }
  // More invocations keep small search batches busy. Large FP16 batches
  // can instead reuse each set of weights over eight rows per invocation.
  return [
    { points: 32, columns: 32, rows: 2 },
    half ? { points: 32, columns: 32, rows: 8, direct: true } : { points: 64, columns: 32, rows: 4 },
  ]
}

export function createPointwiseKernels(half, tiles, { transformer, rotateQKV, fuseAffine, activation }) {
  const modes = [half && !transformer ? "pointwiseUniform" : "pointwise"]
  if (transformer && !half) modes.push("pointwiseInPlace")
  if (transformer) modes.push("pointwiseSwiGLU")
  if (rotateQKV) modes.push("pointwiseRoPE")
  return Object.fromEntries(
    tiles.flatMap((tile, index) => modes.map((mode) => [mode + index, pointwiseKernel(half, tile, mode, activation, fuseAffine)])),
  )
}

function pointwiseKernel(half, { points, columns, rows, direct }, mode, activation, fuseAffine) {
  const rope = mode === "pointwiseRoPE"
  const swiglu = mode === "pointwiseSwiGLU"
  // Keep the projected residual expression and its uniform branch together.
  // An early exit for partial tiles can change FP16 rounding on WebKit.
  const unified = mode === "pointwiseUniform"
  const fusedNorm = unified && fuseAffine
  const residual = mode === "pointwiseInPlace"
  const columnVectors = columns / 4
  const threads = columnVectors * points / rows
  const inputVectors = points * 8
  const weightVectors = 32 * columnVectors
  const repeat = (length, emit) => Array.from({ length }, (_, i) => emit(i)).join("\n")
  // Match directProducts across the batch-width boundary. In half precision,
  // round each four-term product before accumulating in FP32.
  const accumulate = (row, sum, weight) => half
    ? `      ${sum}${row} += vec4<f32>(mat4x4<f16>(${weight}0,${weight}1,${weight}2,${weight}3) * input${row});`
    : repeat(4, (k) => `      ${sum}${row} += input${row}[${k}u] * ${weight}${k};`)
  // Fused epilogues round the projection and residual before the next operation.
  const store = (row, add = residual) => {
    const projected = `Vector(sum${row})`
    if (swiglu) {
      return `let gate = vec4<f32>(${projected});
      let value = vec4<f32>(Vector(valueSum${row}));
      output[offset] = Vector(gate / (1.0 + exp(-gate)) * value);`
    }
    if (rope) return `output[offset] = rotate(${projected}, col, row + ${row}u);`
    const value = add ? `Vector(vec4<f32>(${projected}) + vec4<f32>(output[offset]))` : projected
    return `output[offset] = ${value};`
  }

  const emitRows = (write) => repeat(rows, (r) => `    if (row + ${r}u < rowLimit) {
      let offset = (row + ${r}u) * outputChannels + col;
      ${write(r)}
    }`)
  const cnnStore = (skip, affine) => emitRows((row) => {
    const projected = `Vector(sum${row})`
    const result = skip
      ? `Vector(vec4<f32>(${projected}) + vec4<f32>(skip[offset]))`
      : projected
    if (!affine) return `output[offset] = ${result};`
    return `let value = ${result};
      unnormalized[offset] = value;
      var x = vec4<f32>(value) * multiplier + bias;
${activationCases("params.b.x & 3u", activation)}
      output[offset] = Vector(x);`
  })
  const projectionStore = () => {
    if (!half || mode !== "pointwise") return emitRows(store)
    return `if (params.b.x != 0u) {
${emitRows(row => store(row, true))}
    } else {
${emitRows(store)}
    }`
  }
  const epilogue = (fusedNorm ? `
    if (useAffine) {
      let multiplier = vec4<f32>(affine[col]);
      let bias = vec4<f32>(affine[outputChannels + col]);
      if (useSkip) {
${cnnStore(true, true)}
      } else {
${cnnStore(false, true)}
      }
    } else ` : "") + (unified ? `if (useSkip) {
${cnnStore(true, false)}
    } else {
${cnnStore(false, false)}
    }` : projectionStore())

  const bindings = [READ, READ, WRITE]
  if (unified || rope) bindings.push(READ)
  const affineBinding = bindings.length
  if (fusedNorm) bindings.push(READ, WRITE)
  const code = `${half ? "enable f16;" : ""}
alias Vector = vec4<${half ? "f16" : "f32"}>;
@group(0) @binding(0) var<storage, read> input: array<Vector>;
@group(0) @binding(1) var<storage, read> weights: array<Vector>;
@group(0) @binding(2) var<storage, read_write> output: array<Vector>;
${unified ? "@group(0) @binding(3) var<storage, read> skip: array<Vector>;" : ""}
${rope ? "@group(0) @binding(3) var<storage, read> phases: array<vec2<f32>>;" : ""}
${fusedNorm ? `@group(0) @binding(${affineBinding}) var<storage, read> affine: array<Vector>;` : ""}
${fusedNorm ? `@group(0) @binding(${affineBinding + 1}) var<storage, read_write> unnormalized: array<Vector>;` : ""}
struct Params { a: vec4<u32>, b: vec4<u32> }
@group(0) @binding(${bindings.length}) var<uniform> params: Params;
${direct ? "" : `var<workgroup> tileInput: array<Vector, ${inputVectors}>;
var<workgroup> tileWeight: array<Vector, ${weightVectors}>;`}
${swiglu && !direct ? `var<workgroup> tileValue: array<Vector, ${weightVectors}>;` : ""}
${rope ? `
fn rotate(projected: Vector, column: u32, index: u32) -> Vector {
  let points = params.a.x;
  let heads = params.b.x;
  let span = heads * 8u;
  if (column >= span * 2u) { return projected; }
  let first = (index % points) * (span * 2u) + (column % span) * 2u;
  let phase0 = phases[first];
  let phase1 = phases[first + 1u];
  let xy = vec4<f32>(projected);
  return Vector(vec4<f32>(
    xy.xy * phase0.x + vec2<f32>(-xy.y, xy.x) * phase0.y,
    xy.zw * phase1.x + vec2<f32>(-xy.w, xy.z) * phase1.y
  ));
}
` : ""}
@compute @workgroup_size(${columnVectors}, ${points / rows})
fn main(@builtin(local_invocation_id) local: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
  let inputChannels = params.a.y / 4u;
  let outputChannels = params.a.z / 4u;
  let rowLimit = params.a.x * params.a.w;${unified ? `
  let useSkip = (params.b.x & 4u) != 0u;` : ""}${fusedNorm ? `
  let useAffine = (params.b.x & 8u) != 0u;` : ""}
  let row = group.y * ${points}u + local.y * ${rows}u;
  let col = group.x * ${columnVectors}u + local.x;
${direct ? directProducts({ input: "input", weights: "weights", rows, gated: swiglu }) : `${repeat(rows, (r) => `  var sum${r} = vec4<f32>(0.0);${swiglu ? ` var valueSum${r} = vec4<f32>(0.0);` : ""}`)}
  for (var base = 0u; base < inputChannels; base += 8u) {
    for (var i = lane; i < ${inputVectors}u; i += ${threads}u) {
      let r = group.y * ${points}u + i / 8u;
      let k = base + i % 8u;
      var x = Vector(0);
      if (r < rowLimit && k < inputChannels) { x = input[r * inputChannels + k]; }
      tileInput[i] = x;
    }
    for (var i = lane; i < ${weightVectors}u; i += ${threads}u) {
      let k = base * 4u + i / ${columnVectors}u;
      let c = group.x * ${columnVectors}u + i % ${columnVectors}u;
      var w = Vector(0);
      ${swiglu ? "var v = Vector(0);" : ""}
      if (k < inputChannels * 4u && c < outputChannels) {
        let offset = k * outputChannels${swiglu ? " * 2u" : ""} + c;
        w = weights[offset];
        ${swiglu ? "v = weights[offset + outputChannels];" : ""}
      }
      tileWeight[i] = w;
      ${swiglu ? "tileValue[i] = v;" : ""}
    }
    workgroupBarrier();
    for (var i = 0u; i < 8u; i++) {
${repeat(4, (k) => `      let weight${k} = tileWeight[(i * 4u + ${k}u) * ${columnVectors}u + local.x];`)}
${swiglu ? repeat(4, (k) => `      let value${k} = tileValue[(i * 4u + ${k}u) * ${columnVectors}u + local.x];`) : ""}
${repeat(rows, (r) => `      let input${r} = tileInput[(local.y * ${rows}u + ${r}u) * 8u + i];
${accumulate(r, "sum", "weight")}${swiglu ? "\n" + accumulate(r, "valueSum", "value") : ""}`)}
    }
    workgroupBarrier();
  }`}
  if (col < outputChannels) {
${epilogue}
  }
}
`
  return kernel(code, bindings)
}
