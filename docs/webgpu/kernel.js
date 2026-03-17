export const READ = "read-only-storage"
export const WRITE = "storage"

const LAYER = [READ, READ, WRITE]

export function kernel(code, buffers = LAYER) {
  return { code, buffers }
}

export const DIRECT_ROWS = 6
export const DIRECT_TILE_ROWS = 4 * DIRECT_ROWS

// Each invocation reuses its weights across rows. Clamped loads keep
// edge lanes on the same arithmetic path. Callers mask the corresponding stores.
export function directProducts({ input, weights, plane = "0u", rows = DIRECT_ROWS, gated = false }) {
  const emit = (count, fn) => Array.from({ length: count }, (_, i) => fn(i)).join("\n")
  return `
  let firstRow = ${plane} * rowLimit;
  let firstWeight = ${plane} * inputChannels * 4u * outputChannels + min(col, outputChannels - 1u);
${emit(rows, r => `  let start${r} = (firstRow + min(row + ${r}u, rowLimit - 1u)) * inputChannels;
  var sum${r} = vec4<f32>(0.0);${gated ? ` var valueSum${r} = vec4<f32>(0.0);` : ""}`)}
  for (var k = 0u; k < inputChannels; k++) {
${emit(4, i => gated ? `    let offset${i} = firstWeight + (k * 4u + ${i}u) * outputChannels * 2u;
    let weight${i} = vec4<f16>(${weights}[offset${i}]);
    let value${i} = vec4<f16>(${weights}[offset${i} + outputChannels]);` : `    let weight${i} = vec4<f16>(${weights}[firstWeight + (k * 4u + ${i}u) * outputChannels]);`)}
${emit(rows, r => `    let input${r} = vec4<f16>(${input}[start${r} + k]);`)}
    let m = mat4x4<f16>(weight0,weight1,weight2,weight3);
${gated ? "    let v = mat4x4<f16>(value0,value1,value2,value3);" : ""}
${emit(rows, r => `    sum${r} += vec4<f32>(m * input${r});${gated ? `
    valueSum${r} += vec4<f32>(v * input${r});` : ""}`)}
  }`
}
