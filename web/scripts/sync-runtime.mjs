import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const publicDir = path.join(root, 'public');

function copyMatching(srcDir, dstDir, predicate) {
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

const mpCount = copyMatching(
  path.join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm'),
  path.join(publicDir, 'wasm', 'mediapipe'),
  (n) => /\.(wasm|js|mjs|data)$/i.test(n)
);

const ortCount = copyMatching(
  path.join(root, 'node_modules', 'onnxruntime-web', 'dist'),
  path.join(publicDir, 'wasm', 'ort'),
  (n) => /\.(wasm|mjs)$/i.test(n)
);

const mlArtifacts = path.resolve(root, '..', 'ml', 'artifacts');
const modelCount = copyMatching(
  mlArtifacts,
  path.join(publicDir, 'models'),
  (n) => /\.(onnx|json)$/i.test(n)
);

console.log(`Synced runtime assets -> mediapipe: ${mpCount}, ort: ${ortCount}, models: ${modelCount}`);
