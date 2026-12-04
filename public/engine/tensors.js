// Lane (batch-axis) helpers for row-major typed arrays. Pure data; no ORT, no model knowledge.
export const numel = (dims) => dims.reduce((a, b) => a * b, 1);

// Keep lanes `keep` (indices along `axis`) of an array shaped `dims`. A contiguous run on an
// outermost batch axis is returned as a view, without copying.
export function takeLanes(data, dims, axis, keep) {
  const B = dims[axis], outer = numel(dims.slice(0, axis)), inner = numel(dims.slice(axis + 1));
  const n = keep.length, out = dims.slice();
  out[axis] = n;
  if (outer === 1 && keep.every((k, i) => k === keep[0] + i)) return { data: data.subarray(keep[0] * inner, (keep[0] + n) * inner), dims: out };
  const copy = new data.constructor(outer * n * inner);
  for (let o = 0; o < outer; o++) for (let j = 0; j < n; j++) {
    const src = (o * B + keep[j]) * inner;
    copy.set(data.subarray(src, src + inner), (o * n + j) * inner);
  }
  return { data: copy, dims: out };
}

// Concatenate parts along `axis`; all other dims must match.
export function joinLanes(parts, axis) {
  if (parts.length === 1) return parts[0];
  const dims = parts[0].dims.slice(), outer = numel(dims.slice(0, axis)), inner = numel(dims.slice(axis + 1));
  dims[axis] = parts.reduce((a, p) => a + p.dims[axis], 0);
  const data = new parts[0].data.constructor(numel(dims));
  for (let o = 0, off = 0; o < outer; o++) for (const p of parts) {
    const k = p.dims[axis] * inner;
    data.set(p.data.subarray(o * k, o * k + k), off);
    off += k;
  }
  return { data, dims };
}
