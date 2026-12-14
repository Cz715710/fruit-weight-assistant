import test from 'node:test';
import assert from 'node:assert/strict';
import { hitContour, lineEditor, paint } from '../web/ui/photo.js';

const square = (id, x, y, w) => ({
  id,
  polygon: [[x, y], [x + w, y], [x + w, y + w], [x, y + w]],
  measurement_line: [[x, y + w / 2], [x + w, y + w / 2]],
});
const first = square('first', 50, 100, 100);
const near = square('near', 160, 130, 40);
const far = square('far', 250, 200, 50);

test('hit testing follows concave boundaries and selects the smaller nested object', () => {
  const odd = { id: 'L', polygon: [[0,0], [60,0], [60,25], [25,25], [25,60], [0,60]] };
  const inset = square('small', 5, 5, 10);
  assert.equal(hitContour([odd], 44, 44), null);
  assert.equal(hitContour([odd], 20, 40), 'L');
  assert.equal(hitContour([odd], 25, 50), 'L');
  assert.equal(hitContour([odd], 60, 0), 'L');
  assert.equal(hitContour([odd, inset], 10, 10), 'small');
  assert.equal(hitContour([inset, odd], 10, 10), 'small');
  assert.equal(hitContour([{id: 'bad', polygon: [[0,0], [5,5]]}], 2, 2), null);
});

function editor(ref) {
  const state = { key: 'session', ref, line: ref?.measurement_line, contours: [first, near, far] };
  const chosen = [], changes = [];
  const canvas = {
    width: 400, height: 800,
    getBoundingClientRect: () => ({ left: 21, top: 39, width: 200, height: 400 }),
    setPointerCapture() {},
  };
  lineEditor(canvas, () => state.hidden ? null : state, (line) => {
    changes.push(line);
    state.edited = line;
  }, (id) => chosen.push(id));
  function send(type, x = 274, y = 225) {
    canvas['on' + type]({ type, pointerId: 7, button: 0, clientX: 21 + x / 2, clientY: 39 + y / 2 });
  }
  return { send, chosen, changes, state };
}

test('a tap can choose a candidate before there is a line on a scaled portrait canvas', () => {
  const { send, chosen, changes } = editor();
  send('pointerdown');
  assert.deepEqual(chosen, []);
  send('pointerup');
  assert.deepEqual(chosen, ['far']);
  assert.deepEqual(changes, []);
});

test('a draft without a selected object paints draggable endpoints and survives touch cancellation', () => {
  const { send, chosen, changes, state } = editor();
  const draft = [[100, 150], [220, 150]];
  state.line = state.edited = draft;
  const dots = [];
  const ctx = {
    drawImage() {}, scale() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
    lineTo() {}, stroke() {}, fill() {}, arc(x, y) { dots.push([x, y]); },
  };
  const canvas = { width: 400, height: 800, clientWidth: 200, getContext: () => ctx };
  paint(canvas, canvas, { line: draft });
  assert.deepEqual(dots, [[50,75], [50,75], [110,75], [110,75]]);
  send('pointerdown', 100, 150);
  send('pointermove', 86, 147);
  send('pointercancel');
  assert.deepEqual(changes.at(-1), draft);
  send('pointerdown', 220, 150);
  send('pointermove', 230, 159);
  send('pointerup', 230, 159);
  assert.deepEqual(changes.at(-1), [[100, 150], [230, 159]]);
  assert.deepEqual(chosen, []);
});

test('selection ignores cancelled gestures, swipes, hidden annotations and stale photographs', () => {
  const { send, chosen, changes, state } = editor(first);
  send('pointerdown');
  send('pointercancel');
  send('pointerdown');
  send('pointermove', 320, 230);
  send('pointerup');
  send('pointerdown');
  state.key = 'other-photo';
  send('pointerup');
  send('pointerdown');
  state.hidden = true;
  send('pointerup');
  send('pointerdown');
  state.hidden = false;
  send('pointerup');
  state.edited = first.measurement_line;
  send('pointerdown');
  send('pointerup');
  assert.deepEqual(chosen, []);
  assert.deepEqual(changes, []);
});

test('a mouse can select a neighboring outline or drag through it within the handle padding', () => {
  const { send, chosen, changes } = editor(first);
  send('pointerdown', 180, 150);
  send('pointerup', 180, 150);
  assert.deepEqual(chosen, ['near']);
  send('pointerdown', 180, 150);
  send('pointermove', 198, 150);
  send('pointerup', 198, 150);
  assert.deepEqual(changes.at(-1), [[50, 150], [168, 150]]);
  assert.deepEqual(chosen, ['near']);
});

test('a round contour interpolates its vertices while a box keeps its corners', (t) => {
  const original = globalThis.Path2D;
  t.after(() => {
    if (original) globalThis.Path2D = original;
    else delete globalThis.Path2D;
  });
  globalThis.Path2D = class {
    lines = 0;
    curves = 0;
    moveTo() {}
    lineTo() { this.lines++; }
    bezierCurveTo() { this.curves++; }
    closePath() { this.closed = true; }
  };
  const strokes = [];
  const ctx = {
    save() {}, restore() {}, scale() {}, drawImage() {}, beginPath() {}, moveTo() {},
    lineTo() {}, arc() {}, fill() {},
    stroke(path) { if (path) strokes.push([path, this.lineWidth]); },
  };
  const canvas = { width: 400, height: 800, clientWidth: 200, getContext: () => ctx };
  const polygon = Array.from({ length: 16 }, (_, i) => [
    260 + 42 * Math.cos(i * Math.PI / 8), 200 + 38 * Math.sin(i * Math.PI / 8),
  ]);
  paint(canvas, canvas, { ref: first, contours: [first, { id: 'coin', polygon }] });
  assert.equal(strokes.length, 4);
  assert.equal(strokes[0][0].curves, 16);
  assert.equal(strokes[2][0].lines, 3);
  assert.ok(strokes.every(([path]) => path.closed));
  assert.ok(strokes[3][1] > strokes[1][1]);
  strokes.length = 0;
  paint(canvas, canvas, {});
  assert.equal(strokes.length, 0);
});
