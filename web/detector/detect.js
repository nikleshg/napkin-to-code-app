// The free mode: find the elements of a sketch with our own small detector, in the browser.
// Mirrors detector/data.py (letterbox, normalisation) and detector/model.py (decoding).
import { toHtml } from "./layout.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
let loading = null;

function script(src) {
  return new Promise((resolve, reject) => {
    const tag = Object.assign(document.createElement("script"), { src, onload: resolve });
    tag.onerror = () => reject(new Error("Couldn't load the detector. Check your connection."));
    document.head.append(tag);
  });
}

// Downloaded on first use, so visitors who only look at examples don't pay for it.
function load() {
  loading ??= (async () => {
    if (!globalThis.ort) await script(`${ORT}ort.wasm.min.js`);
    globalThis.ort.env.wasm.wasmPaths = ORT;
    globalThis.ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers threads need
    const meta = await (await fetch(new URL("meta.json", import.meta.url))).json();
    const url = new URL("sketch.onnx", import.meta.url).href;
    return { meta, session: await globalThis.ort.InferenceSession.create(url) };
  })().catch((error) => {
    loading = null;
    throw error;
  });
  return loading;
}

function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

export function decode(scores, size, offset, meta) {
  const cells = meta.size / meta.stride;
  const area = cells * cells;
  const found = [];
  for (let i = 0; i < scores.length; i++) {
    if (scores[i] < meta.threshold) continue;
    const at = i % area;
    const x = at % cells;
    const y = Math.floor(at / cells);
    const cx = (x + offset[at]) * meta.stride;
    const cy = (y + offset[area + at]) * meta.stride;
    const w = Math.exp(size[at]) * meta.stride;
    const h = Math.exp(size[area + at]) * meta.stride;
    found.push({ name: meta.classes[Math.floor(i / area)], score: scores[i], x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
  }
  const kept = [];
  for (const d of found.sort((a, b) => b.score - a.score)) {
    if (kept.every((k) => iou(d, k) < 0.6)) kept.push(d);
  }
  return kept;
}

// Returns the detections in the sketch's own pixels.
export async function detect(blob) {
  const { meta, session } = await load();
  const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const factor = meta.size / Math.max(bitmap.width, bitmap.height);
  const canvas = new OffscreenCanvas(meta.size, meta.size);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = `rgb(${MEAN.map((v) => Math.round(v * 255))})`;
  ctx.fillRect(0, 0, meta.size, meta.size);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, Math.round(bitmap.width * factor), Math.round(bitmap.height * factor));
  const { data } = ctx.getImageData(0, 0, meta.size, meta.size);
  const pixels = meta.size * meta.size;
  const input = new Float32Array(3 * pixels);
  for (let i = 0; i < pixels; i++) {
    for (let c = 0; c < 3; c++) input[c * pixels + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  }
  const out = await session.run({ image: new globalThis.ort.Tensor("float32", input, [1, 3, meta.size, meta.size]) });
  const boxes = decode(out.scores.data, out.size.data, out.offset.data, meta).map((b) => ({
    ...b,
    x1: b.x1 / factor, y1: b.y1 / factor, x2: b.x2 / factor, y2: b.y2 / factor,
  }));
  return { boxes, width: bitmap.width, height: bitmap.height };
}

export async function generate(blob) {
  const { boxes, width, height } = await detect(blob);
  if (!boxes.length) throw new Error("No elements found. Draw boxes, buttons, fields or images and try again.");
  return toHtml(boxes, width, height);
}
