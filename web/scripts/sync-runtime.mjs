import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const publicDir = path.join(root, 'public');

function cleanAndCopyMatching(srcDir, dstDir, predicate) {
  fs.rmSync(dstDir, { recursive: true, force: true });
  fs.mkdirSync(dstDir, { recursive: true });
  if (!fs.existsSync(srcDir)) return 0;
  let count = 0;
  for (const name of fs.readdirSync(srcDir)) {
    if (!predicate(name)) continue;
    const src = path.join(srcDir, name);
    const dst = path.join(dstDir, name);
    if (fs.statSync(src).isFile()) {
      fs.copyFileSync(src, dst);
      count += 1;
    }
  }
  return count;
}

const mpCount = cleanAndCopyMatching(
  path.join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm'),
  path.join(publicDir, 'wasm', 'mediapipe'),
  (n) => /\.(wasm|js|mjs|data)$/i.test(n)
);

// Keep only the standard SIMD WASM runtime (< 25 MiB Cloudflare asset cap; excludes jsep/asyncify > 27 MB).
const ALLOWED_ORT_FILES = new Set([
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort.wasm.min.mjs',
]);

const ortCount = cleanAndCopyMatching(
  path.join(root, 'node_modules', 'onnxruntime-web', 'dist'),
  path.join(publicDir, 'wasm', 'ort'),
  (n) => ALLOWED_ORT_FILES.has(n)
);

const mlArtifacts = path.resolve(root, '..', 'ml', 'artifacts');
let modelCount = 0;
if (fs.existsSync(mlArtifacts)) {
  const modelsDir = path.join(publicDir, 'models');
  fs.mkdirSync(modelsDir, { recursive: true });
  for (const name of fs.readdirSync(mlArtifacts)) {
    if (!/\.(onnx|json)$/i.test(name)) continue;
    fs.copyFileSync(path.join(mlArtifacts, name), path.join(modelsDir, name));
    modelCount += 1;
  }
}

console.log(`Synced runtime assets -> mediapipe: ${mpCount}, ort: ${ortCount}, models: ${modelCount}`);
