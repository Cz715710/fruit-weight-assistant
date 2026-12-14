import test from 'node:test';
import assert from 'node:assert/strict';
import { lineEditor } from '../web/ui/photo.js';
import { linePicker } from '../web/ui/line-picker.js';

function surface() {
  const box = { left: 17, top: 23, width: 200, height: 300 };
  const ctx = new Proxy({}, {get: () => () => {}});
  const canvas = {
    width: 800, height: 1200, clientWidth: 200,
    getBoundingClientRect: () => box,
    setPointerCapture() {}, getContext: () => ctx, focus() {},
  };
  function pointer(type, x, y, extra) {
    canvas['on' + type]({
      type, pointerId: 5, button: 0, pointerType: 'touch',
      clientX: box.left + x, clientY: box.top + y, ...extra,
    });
  }
  function key(key, extra) {
    let handled = false;
    canvas.onkeydown({key, preventDefault() { handled = true; }, ...extra});
    return handled;
  }
  return { canvas, box, pointer, key };
}

const initial = [[80, 120], [200, 120]];
test('swiping over a neighboring reference cannot move the selected endpoint', () => {
  const { canvas, pointer } = surface(), changes = [], picks = [];
  const state = { key: 'photo', line: initial, ref: { id: 'A' },
    contours: [{ id: 'B', polygon: [[232,80],[296,80],[296,180],[232,180]] }] };
  lineEditor(canvas, () => state, line => changes.push(line), id => picks.push(id));
  pointer('pointerdown', 65, 30);
  pointer('pointerup', 65, 37);
  assert.deepEqual(changes, []);
  assert.deepEqual(picks, []);
  pointer('pointerdown', 65, 30);
  pointer('pointerup', 65, 31);
  assert.deepEqual(picks, ['B']);
});
function editor() {
  const target = surface(), state = { key: 'order', line: initial, edited: null };
  const changes = [];
  lineEditor(target.canvas, () => state, (line, preview) => {
    changes.push({line, preview});
    state.edited = line;
    state.line = line || initial;
  });
  return {...target, state, changes};
}

test('the release coordinate completes a fast drag, also when the last move was coalesced', () => {
  const {pointer, state} = editor();
  pointer('pointerdown', 20, 30);
  pointer('pointerup', 16, 35);
  assert.deepEqual(state.edited, [[64, 140], [200, 120]]);
  pointer('pointerdown', 50, 30);
  pointer('pointermove', 56, 37);
  pointer('pointerup', 70, 44);
  assert.deepEqual(state.edited, [[64, 140], [280, 176]]);
});

test('tapping or moving back does not create a spurious edit on a downscaled photo', () => {
  const {pointer, changes, state} = editor();
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 21, 30);
  pointer('pointerup', 21, 30);
  assert.equal(changes.length, 0);
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 35, 40);
  pointer('pointerup', 20, 30);
  assert.equal(state.edited, null);
});

test('the middle of a short coin diameter moves both points and clamps the complete segment', () => {
  const {pointer, state} = editor();
  pointer('pointerdown', 35, 30);
  pointer('pointermove', 55, 35);
  pointer('pointerup', 55, 35);
  assert.deepEqual(state.line, [[160, 140], [280, 140]]);
  pointer('pointerdown', 55, 35);
  pointer('pointerup', -50, -40);
  assert.deepEqual(state.line, [[0, 0], [120, 0]]);
});

test('Escape rolls back only the pending preview and ignores the later release', () => {
  const {pointer, key, state} = editor();
  key('ArrowRight', {shiftKey: true});
  const before = state.edited;
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 34, 34);
  assert.notDeepEqual(state.edited, before);
  assert.equal(key('Escape'), true);
  pointer('pointerup', 40, 40);
  assert.deepEqual(state.edited, before);
  key('ArrowDown', {altKey: true});
  assert.deepEqual(state.edited, [[83,120],[200,123]]);
});

test('a zero-sized canvas, secondary touch and interrupted capture never produce an invalid line', () => {
  const {box, pointer, changes, state} = editor();
  pointer('pointerdown', 20, 30, {isPrimary: false});
  pointer('pointermove', 12, 40);
  pointer('pointerup', 12, 40);
  assert.equal(changes.length, 0);
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 30, 49);
  box.height = 0;
  pointer('pointermove', 30, 80);
  pointer('pointerup', 30, 80);
  assert.equal(state.edited, null);
  assert.ok(changes.every(({line}) => !line || line.flat().every(Number.isFinite)));
});

test('a panel sliding into place under a stationary pointer is still a tap', () => {
  const {box, pointer, changes} = editor();
  pointer('pointerdown', 20, 30, {pointerType: 'mouse'});
  box.top -= 12;
  pointer('pointerup', 20, 42, {pointerType: 'mouse'});
  assert.equal(changes.length, 0);
});

function picker(t) {
  const target = surface(), accepted = [];
  const elements = {
    pickCanvas: target.canvas,
    linePicker: {
      open: false,
      showModal() { this.open = true; },
      close() { this.open = false; },
      addEventListener(name, fn) { this['on' + name] = fn; },
    },
    checkPick: {classList: {toggle() {}}},
    clearPick: {}, pickHint: {}, pickCoinPanel: {},
    pickCoins: {children: [], replaceChildren(...rows) { this.children = rows; }},
  };
  const {document: previousDocument, ResizeObserver: previousObserver} = globalThis;
  t.after(() => {
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
    if (previousObserver === undefined) delete globalThis.ResizeObserver;
    else globalThis.ResizeObserver = previousObserver;
  });
  globalThis.document = {getElementById: (id) => elements[id]};
  globalThis.ResizeObserver = class { observe() {} };
  const pick = linePicker();
  const open = () => pick({width: 800, height: 1200}, (line) => accepted.push(line));
  open();
  function draw() {
    target.pointer('pointerdown', 20, 30);
    target.pointer('pointerup', 80, 30);
  }
  return {...target, ...elements, accepted, draw, open};
}

test('manual picker preserves the grab offset, including taps inside handle padding', t => {
  const {draw, pointer, checkPick, accepted} = picker(t);
  draw();
  pointer('pointerdown', 25, 32);
  pointer('pointerup', 25, 32);
  pointer('pointerdown', 75, 34);
  pointer('pointerup', 85, 40);
  checkPick.onclick();
  assert.deepEqual(accepted, [[[80, 120], [360, 144]]]);
});

test('a first tap during the dialog entrance animation never fabricates an endpoint', t => {
  const {box, pointer, checkPick, accepted} = picker(t);
  pointer('pointerdown', 20, 30, {pointerType: 'mouse'});
  box.top -= 12;
  pointer('pointerup', 20, 42, {pointerType: 'mouse'});
  assert.equal(checkPick.disabled, true);
  pointer('pointerdown', 80, 30);
  pointer('pointerup', 80, 30);
  checkPick.onclick();
  assert.deepEqual(accepted, [[[80,120],[320,120]]]);
});

test('cancelling a new line restores keyboard cursor, then ignores the old pointer release', t => {
  const {key, pointer, checkPick, accepted} = picker(t);
  key('ArrowLeft', {shiftKey: true});
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 50, 30);
  assert.equal(key('Escape'), true);
  pointer('pointerup', 92, 46);
  key('Enter');
  key('ArrowRight', {shiftKey: true});
  key('Enter');
  checkPick.onclick();
  assert.deepEqual(accepted, [[[390,600],[400,600]]]);
});

test('cancelled gestures restore the previous line and a late dialog close cannot wipe a reopened picker', t => {
  const {draw, pointer, checkPick, linePicker, open, accepted} = picker(t);
  draw();
  pointer('pointerdown', 20, 30);
  pointer('pointermove', 40, 40);
  assert.equal(checkPick.disabled, true);
  pointer('lostpointercapture', 0, 0);
  checkPick.onclick();
  assert.deepEqual(accepted, [[[80, 120], [320, 120]]]);
  open();
  linePicker.onclose();
  draw();
  checkPick.onclick();
  assert.equal(accepted.length, 2);
});

test('keyboard placement ignores repeated Enter, then adjusts the selected endpoints', t => {
  const {key, checkPick, accepted} = picker(t);
  key('Enter');
  key('Enter', {repeat: true});
  key('ArrowRight', {shiftKey: true});
  key(' ');
  assert.equal(checkPick.disabled, false);
  key('ArrowUp', {shiftKey: true});
  key('ArrowDown', {altKey: true});
  checkPick.onclick();
  assert.deepEqual(accepted, [[[400,599],[410,601]]]);
});

test('closed dialogs cannot submit twice before the asynchronous close event', t => {
  const {draw, checkPick, accepted} = picker(t);
  draw();
  checkPick.onclick();
  checkPick.onclick();
  assert.equal(accepted.length, 1);
});
