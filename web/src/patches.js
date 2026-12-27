export const GRID = 32;
export const PATCHES = GRID * GRID;
export const MIN_REFS = 5;
export const MAX_REFS = 10;

// Fixed distance scale from the VisA validation photos: 99% of intact patches are below about 0.13,
// and nine in ten intact photos stay below about 0.21 at their most unusual patch
const VISIBLE_FROM = 0.13;
const FULL_FROM = 0.28;
const MAX_ALPHA = 0.72;

// Threshold that separates values into two groups with the largest between-group variance (Otsu)
export function otsu(values, bins = 128) {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const width = (max - min) / bins;
  if (!width) return max;
  const counts = new Float64Array(bins);
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v - min) / width))]++;
  const center = (i) => min + (i + 0.5) * width;
  let total = 0;
  counts.forEach((n, i) => {
    total += n * center(i);
  });

  const between = new Float64Array(bins - 1);
  let below = 0;
  let sumBelow = 0;
  for (let i = 0; i < bins - 1; i++) {
    below += counts[i];
    sumBelow += counts[i] * center(i);
    const above = values.length - below;
    between[i] = below * above * (sumBelow / Math.max(below, 1) - (total - sumBelow) / Math.max(above, 1)) ** 2;
  }
  // Every threshold inside an empty gap is equally good, take the middle one
  const best = Math.max(...between) * (1 - 1e-9);
  let sum = 0;
  let ties = 0;
  between.forEach((b, i) => {
    if (b < best) return;
    sum += min + (i + 1) * width;
    ties++;
  });
  return sum / ties;
}

// Test patches that look like the outer ring of the intact photos. Unknown objects do not count as background.
export function backgroundPatches(test, refs, dim) {
  const prototype = new Float64Array(dim);
  for (const ref of refs) {
    for (let p = 0; p < PATCHES; p++) {
      const row = Math.floor(p / GRID);
      const col = p % GRID;
      if (row > 0 && row < GRID - 1 && col > 0 && col < GRID - 1) continue;
      for (let d = 0; d < dim; d++) prototype[d] += ref[p * dim + d];
    }
  }
  const norm = Math.hypot(...prototype);
  const similarity = (feats, p) => {
    let dot = 0;
    for (let d = 0; d < dim; d++) dot += feats[p * dim + d] * prototype[d];
    return dot / norm;
  };
  const known = new Float32Array(refs.length * PATCHES);
  refs.forEach((ref, i) => {
    for (let p = 0; p < PATCHES; p++) known[i * PATCHES + p] = similarity(ref, p);
  });
  const threshold = otsu(known);
  return Array.from({ length: PATCHES }, (_, p) => similarity(test, p) > threshold);
}

// Distance to the closest reference patch, 0 on the background, null with fewer than MIN_REFS photos
export function patchDistances(similarities, isBackground) {
  if (similarities.length < MIN_REFS) return null;
  const dists = new Float32Array(PATCHES);
  for (let p = 0; p < PATCHES; p++) {
    if (isBackground?.[p]) continue;
    let top = -1;
    for (const s of similarities) if (s[p] > top) top = s[p];
    dists[p] = Math.max(0, 1 - top);
  }
  return dists;
}

export function hottestPatch(dists) {
  let hot = 0;
  for (let p = 1; p < dists.length; p++) if (dists[p] > dists[hot]) hot = p;
  return hot;
}

export function highlightStrength(distance) {
  return Math.max(0, Math.min(1, (distance - VISIBLE_FROM) / (FULL_FROM - VISIBLE_FROM)));
}

export function highlightAlpha(distance) {
  return highlightStrength(distance) ** 1.6 * MAX_ALPHA;
}
