import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
const { buildCloud, mountCloud } = createRequire(import.meta.url)('../web/fruit-mesh.js');

// A subsampled visible surface with an unobserved central patch.
function ring() {
  const pixels = [], points = [];
  for (let y = -100; y <= 100; y++) for (let x = -100; x <= 100; x++) {
    const r = Math.hypot(x, y);
    if (r <= 100 && r >= 25) pixels.push([x+100,y+100]);
  }
  const visible_pixels = pixels.length;
  let seed = 824;
  for (let i = 0; i < 1500; i++) {
    seed = (1664525*seed + 1013904223) >>> 0;
    const j = i + seed % (pixels.length-i);
    [pixels[i], pixels[j]] = [pixels[j], pixels[i]];
    const [x,y] = pixels[i];
    points.push([x-100, y-100, Math.hypot(x-100,y-100)*.2, 168, 67, 56]);
  }
  return { points, visible_pixels, pixel_xy: pixels.slice(0,points.length) };
}

function paint(surface) {
  const ctx = {
    setTransform() {}, beginPath() {}, fill() {},
    fillRect(x,y,w) { if (w < 220) mark(x+w/2,y+w/2,w/2,false); },
    arc(x,y,r) { mark(x,y,r,true); },
  };
  const coverage = new Uint8Array(220*220);
  let marks = 0;
  function mark(x,y,r,round) {
    marks++;
    for (let u = Math.ceil(x-r); u <= x+r; u++) for (let v = Math.ceil(y-r); v <= y+r; v++)
      if (!round || Math.hypot(u-x,v-y) <= r) coverage[v*220+u] = 1;
  }
  const element = () => ({
    style: {}, dataset: {}, addEventListener() {}, setAttribute() {}, append() {}, replaceChildren() {},
    getContext: () => ctx, getBoundingClientRect: () => ({ width:220, height:220 }),
  });
  const win = globalThis.window, doc = globalThis.document;
  globalThis.window = { requestAnimationFrame: () => 1, cancelAnimationFrame() {} };
  globalThis.document = { createElement: element };
  try {
    const viewer = mountCloud(element(), surface, { compact: true });
    viewer.draw();
    viewer.dispose();
  } finally {
    if (win) globalThis.window = win; else delete globalThis.window;
    if (doc) globalThis.document = doc; else delete globalThis.document;
  }
  assert.equal(marks, surface.points.length);
  let visible = 0, filled = 0;
  for (let y = 0; y < 220; y++) for (let x = 0; x < 220; x++) {
    const radius = Math.hypot(x-110, y-220*.48);
    if (radius < 13) assert.equal(coverage[y*220+x], 0);
    if (radius > 34 && radius < 79) {
      visible++;
      filled += coverage[y*220+x];
    }
  }
  return filled / visible;
}

test('local splats close small sampling gaps and leave an unobserved region clear', t => {
  const surface = ring(), before = structuredClone(surface);
  const legacy = paint({ points: surface.points });
  const filled = paint(surface);
  t.diagnostic(`synthetic interior coverage ${(legacy*100).toFixed(1)}% → ${(filled*100).toFixed(1)}%`);
  assert.ok(filled > .9 && filled-legacy > .12);
  assert.deepEqual(surface, before);
  assert.equal(buildCloud(surface).vertices.length, 1500);
});

test('isolated points, sudden depth jumps and incomplete source coordinates keep point rendering', () => {
  const pixels = [[0,0],[1,0],[0,1],[1,1],[2,1],[100,100]];
  const points = pixels.map(([x,y],i) => [x,y,i === 4 ? 20 : 0]);
  const surface = { points, pixel_xy:pixels, visible_pixels:6 };
  assert.deepEqual(buildCloud(surface).radii, [1,1,1,1,0,0]);
  assert.equal(buildCloud({ ...surface, pixel_xy:pixels.slice(1) }).radii, null);
  assert.equal(buildCloud({ ...surface, points:[null,...points.slice(1)] }).radii, null);
});
