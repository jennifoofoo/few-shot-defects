import { describe, expect, it } from "vitest";
import { rotateTensor } from "./image.js";
import {
  backgroundPatches,
  highlightAlpha,
  hottestPatch,
  MIN_REFS,
  otsu,
  PATCHES,
  patchDistances,
} from "./patches.js";

const DIM = 8;

function photo(seed) {
  let state = seed;
  const next = () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648 - 0.5;
  };
  const feats = new Float32Array(PATCHES * DIM);
  for (let p = 0; p < PATCHES; p++) {
    const v = Array.from({ length: DIM }, next);
    const norm = Math.hypot(...v);
    v.forEach((x, d) => {
      feats[p * DIM + d] = x / norm;
    });
  }
  return feats;
}

const refs = [1, 2, 3, 4, 5, 6].map(photo);
// Plain version of web/public/model/match.onnx
const similarities = (test, bank) =>
  bank.map((ref) =>
    Float32Array.from({ length: PATCHES }, (_, p) => {
      let best = -1;
      for (let b = 0; b < PATCHES; b++) {
        let dot = 0;
        for (let d = 0; d < DIM; d++) dot += test[p * DIM + d] * ref[b * DIM + d];
        best = Math.max(best, dot);
      }
      return best;
    }),
  );

describe("patch distances", () => {
  it("use the closest patch over all photos", () => {
    const sims = Array.from({ length: MIN_REFS }, (_, i) => new Float32Array(PATCHES).fill(0.1 * i));
    expect(patchDistances(sims)[0]).toBeCloseTo(1 - 0.1 * (MIN_REFS - 1));
  });

  it("are close to 0 for a photo that is also a reference", () => {
    expect(Math.max(...patchDistances(similarities(refs[2], refs)))).toBeLessThan(1e-5);
  });

  it("change when the matching reference is removed", () => {
    const sims = similarities(refs[2], refs);
    expect(Math.max(...patchDistances(sims.filter((_, i) => i !== 2)))).toBeGreaterThan(0.01);
  });

  it("give no result with too few photos", () => {
    const sims = similarities(photo(99), refs);
    expect(patchDistances(sims.slice(0, MIN_REFS - 1))).toBeNull();
    expect(patchDistances(sims.slice(0, MIN_REFS))).not.toBeNull();
  });

  it("locate the hottest patch", () => {
    const dists = new Float32Array(PATCHES).fill(0.02);
    dists[321] = 0.4;
    expect(hottestPatch(dists)).toBe(321);
  });
});

describe("background", () => {
  // Background everywhere, an object in the middle, optionally something unknown near a corner
  function scene(unknown) {
    const feats = new Float32Array(PATCHES * DIM);
    for (let p = 0; p < PATCHES; p++) {
      const row = Math.floor(p / 32);
      const col = p % 32;
      const inside = (from, to) => row >= from && row < to && col >= from && col < to;
      feats[p * DIM + (unknown && inside(3, 6) ? 2 : inside(10, 22) ? 1 : 0)] = 1;
    }
    return feats;
  }

  it("covers the plain surface but not the object or unknown things", () => {
    const bg = backgroundPatches(scene(true), [scene(false)], DIM);
    expect(bg[0]).toBe(true);
    expect(bg[15 * 32 + 15]).toBe(false);
    expect(bg[4 * 32 + 4]).toBe(false);
  });

  it("gets distance 0", () => {
    const sims = Array.from({ length: MIN_REFS }, () => new Float32Array(PATCHES).fill(0.5));
    const dists = patchDistances(sims, Array.from({ length: PATCHES }, (_, p) => p === 7));
    expect(dists[7]).toBe(0);
    expect(dists[8]).toBeCloseTo(0.5);
  });

  it("uses a threshold in the middle of an empty gap", () => {
    expect(otsu([...Array(50).fill(0.1), ...Array(20).fill(0.9)])).toBeCloseTo(0.5);
  });
});

describe("rotation", () => {
  it("turns counterclockwise like torch.rot90 and returns after four turns", () => {
    const plane = [1, 2, 3, 4];
    const x = new Float32Array([...plane, ...plane, ...plane]);
    expect(Array.from(rotateTensor(x, 1, 2).slice(0, 4))).toEqual([2, 4, 1, 3]);
    expect(rotateTensor(x, 4, 2)).toEqual(x);
  });
});

describe("highlight", () => {
  // Peak distances of the bundled example photos
  it("stays pale for intact photos and is strong for damaged ones", () => {
    for (const peak of [0.13, 0.139, 0.165]) expect(highlightAlpha(peak)).toBeLessThan(0.25);
    for (const peak of [0.377, 0.395, 0.46]) expect(highlightAlpha(peak)).toBeCloseTo(0.72);
  });

  it("is invisible for ordinary patches", () => {
    expect(highlightAlpha(0.05)).toBe(0);
  });
});
