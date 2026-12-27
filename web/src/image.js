export const IMG_SIZE = 448;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

export async function loadImage(input) {
  if (typeof input !== "string") return decodeBlob(input);
  const resp = await fetch(input);
  if (!resp.ok) throw new Error(`${input} returned ${resp.status}`);
  return decodeBlob(await resp.blob());
}

async function decodeBlob(blob) {
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(blob, { imageOrientation: "from-image" });
    } catch {
      // Fall back to an image element
    }
  }
  const url = URL.createObjectURL(blob);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("this browser cannot open the file as an image"));
    };
    img.src = url;
  });
}

function drawTo(source, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, width, height);
  return canvas;
}

// Halving steps avoid aliasing on large photos
export function resize(source, width, height) {
  let current = source;
  while (current.width > width * 2 || current.height > height * 2) {
    current = drawTo(
      current,
      Math.max(width, Math.ceil(current.width / 2)),
      Math.max(height, Math.ceil(current.height / 2)),
    );
  }
  return drawTo(current, width, height);
}

export function fitWithin(source, maxSide) {
  const scale = Math.min(1, maxSide / Math.max(source.width, source.height));
  return resize(source, Math.round(source.width * scale), Math.round(source.height * scale));
}

// Same preprocessing as src/fewshot_eval.py
export function imageToTensor(source) {
  const { data } = resize(source, IMG_SIZE, IMG_SIZE)
    .getContext("2d")
    .getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const n = IMG_SIZE * IMG_SIZE;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[c * n + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  }
  return out;
}

// Quarter turns of a square [3, size, size] tensor
export function rotateTensor(tensor, turns, size = IMG_SIZE) {
  let current = tensor;
  for (let t = 0; t < turns; t++) {
    const out = new Float32Array(current.length);
    for (let c = 0; c < 3; c++) {
      const plane = c * size * size;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) out[plane + y * size + x] = current[plane + x * size + size - 1 - y];
      }
    }
    current = out;
  }
  return current;
}
