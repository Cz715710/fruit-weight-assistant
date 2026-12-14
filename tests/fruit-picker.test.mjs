import test from 'node:test';
import assert from 'node:assert/strict';
import { fruitSelection, mountFruitPicker } from '../web/ui/fruit-picker.js';
import { hitContour, lineEditor } from '../web/ui/photo.js';
import { createWriter } from '../web/ui/api.js';
import { fruitNumber } from '../web/ui/domain.js';

function observation(...rows) {
  return {
    capture_token: 'photo-a',
    fruit_selection_required: true,
    detected_instances: rows.map(([label, flags], index) => {
      const x = index * 90 + 10;
      return {
        label, instance_id: 'f' + (index + 1), box: [x, 20, x + 80, 100],
        mask: [[x + 40, 20], [x + 80, 60], [x + 40, 100], [x, 60]], ...flags,
      };
    }),
  };
}

test('photo numbers survive subset selection and the alignment view', () => {
  const selected = [{ instance_id: 'i2' }, { instance_id: 'i5' }];
  assert.deepEqual(selected.map(fruitNumber), [2, 5]);
  assert.equal(fruitNumber({ id: 'i5' }, 0), 5);
  assert.equal(fruitNumber({ id: 'arbitrary-internal-id' }, 0), 1);
});

test('all complete fruits selected by default, truncated/unclear/unsupported never submitted', () => {
  const obs = observation(['apple'], ['apple', { truncated: true }], ['apple', { quality_ok: false }],
    ['apple', { occluded: true }], ['pear']);
  const original = structuredClone(obs);
  const picker = fruitSelection(obs);
  assert.deepEqual(picker.request(obs), { capture_token: 'photo-a', instance_ids: ['f1', 'f4'] });
  picker.clear();
  for (const id of ['f2', 'f3', 'f5', 'missing']) picker.toggle(id);
  assert.throws(() => picker.request(obs), /至少|先选/);
  picker.toggle('f4');
  picker.toggle('f1');
  assert.deepEqual(picker.request(obs).instance_ids, ['f1', 'f4']);
  picker.toggle('f1');
  assert.deepEqual(picker.request(obs).instance_ids, ['f4']);
  picker.selectAll();
  assert.deepEqual(picker.request(obs).instance_ids, ['f1', 'f4']);
  assert.deepEqual(obs, original);
});

test('tapping another species starts with that fruit, switching tabs picks the eligible group', () => {
  const obs = observation(['apple'], ['orange'], ['strawberry'], ['orange'], ['apple'], ['apple']);
  const picker = fruitSelection(obs);
  assert.equal(picker.active.label, 'apple');
  picker.toggle('f4');
  assert.deepEqual(picker.request(obs).instance_ids, ['f4']);
  picker.toggle('f2');
  assert.deepEqual(picker.request(obs).instance_ids, ['f2', 'f4']);
  picker.switchGroup('strawberry');
  assert.deepEqual(picker.request(obs).instance_ids, ['f3']);
  picker.switchGroup('apple');
  assert.deepEqual(picker.request(obs).instance_ids, ['f1', 'f5', 'f6']);
  assert.equal(fruitSelection(obs, 'orange').active.label, 'orange');
});

test('switching types or refreshing keeps each subset, including empty ones, on this photo only', () => {
  const obs = observation(['apple'], ['orange'], ['apple'], ['orange'], ['strawberry']);
  const pick = fruitSelection(obs);
  pick.toggle('f1');
  pick.switchGroup('orange');
  pick.clear();
  pick.switchGroup('strawberry');
  const saved = JSON.parse(JSON.stringify(pick.snapshot()));
  const again = fruitSelection(obs, 'apple', saved);
  assert.deepEqual(again.request(obs).instance_ids, ['f5']);
  again.switchGroup('orange');
  assert.throws(() => again.request(obs));
  again.toggle('f2');
  again.switchGroup('apple');
  assert.deepEqual(again.request(obs).instance_ids, ['f3']);
  again.switchGroup('orange');
  assert.deepEqual(again.request(obs).instance_ids, ['f2']);
  const next = { ...obs, capture_token: 'other' };
  assert.deepEqual(fruitSelection(next, 'apple', saved).request(next).instance_ids, ['f1', 'f3']);
  saved.groups.find(g => g.label === 'apple').ids = ['f2'];
  const poisoned = fruitSelection(obs, 'apple', saved);
  poisoned.switchGroup('apple');
  assert.deepEqual(poisoned.request(obs).instance_ids, ['f1', 'f3']);
});

test('resized canvas matches fruit contours, not overlapping bounding-box corners', () => {
  const obs = observation(['orange'], ['orange']);
  const picker = fruitSelection(obs);
  assert.equal(hitContour(picker.items, 11, 22), null);
  const canvas = {
    width: 200, height: 120,
    getBoundingClientRect: () => ({ left: 5, top: 8, width: 100, height: 60 }),
    setPointerCapture() {},
  };
  const state = { key: obs.capture_token, contours: picker.items };
  lineEditor(canvas, () => state, () => assert.fail('unexpected drag'), picker.toggle);
  const tap = { pointerId: 4, button: 0, clientX: 75, clientY: 38 };
  canvas.onpointerdown(tap);
  canvas.onpointerup({ ...tap, type: 'pointerup' });
  assert.deepEqual(picker.request(obs).instance_ids, ['f1']);
  canvas.onpointerdown(tap);
  state.key = 'new-capture';
  canvas.onpointerup({ ...tap, type: 'pointerup' });
  assert.deepEqual(picker.request(obs).instance_ids, ['f1']);
});

test('selection is capture-bound, only IDs posted, retry uses original token and request ID', async () => {
  const obs = observation(['apple'], ['apple']);
  const picker = fruitSelection(obs);
  picker.toggle('f1');
  assert.throws(() => picker.request({ ...obs, capture_token: 'photo-b' }), /照片/);
  assert.throws(() => picker.request({ ...obs, fruit_selection_required: false }), /照片/);
  const calls = [];
  const writer = createWriter(async (url, payload) => {
    calls.push({ url, payload });
    if (calls.length === 1) throw new Error('connection');
    return { status: 'need_reference' };
  });
  const url = '/api/orders/one/select-fruit';
  await assert.rejects(writer.post(url, picker.request(obs), (updated) => updated.status), /connection/);
  assert.equal(await writer.retry(), 'need_reference');
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0], calls[1]);
  const { request_id, ...body } = calls[0].payload;
  assert.ok(request_id);
  assert.deepEqual(body, { capture_token: obs.capture_token, instance_ids: ['f2'] });
});

test('picker controls keep number and photo selections synchronized and block empty submission', (t) => {
  const previous = globalThis.document;
  t.after(() => {
    if (previous) globalThis.document = previous;
    else delete globalThis.document;
  });
  class Element {
    dataset = {};
    classList = { add() {} };
    children = [];
    append(child) { this.children.push(child); }
    replaceChildren(...children) { this.children = children; }
    setAttribute(key, value) { this[key] = value; }
  }
  const els = {};
  globalThis.document = {
    createElement: () => new Element(), createElementNS: () => new Element(),
    getElementById: (id) => els[id] ??= new Element(),
  };
  const obs = observation(['apple'], ['orange'], ['orange'], ['orange', { truncated: true }]);
  const paints = [];
  const picker = mountFruitPicker(obs, 'auto', (state) => paints.push([...state.selected]));
  assert.equal(els.fruitTypes.hidden, false);
  assert.equal(els.fruitNumbers.children[3].disabled, true);
  assert.equal(els.confirmFruit.textContent, '确认选择 · 2 颗');
  picker.toggle('f3');
  assert.equal(els.fruitNumbers.children[2]['aria-pressed'], 'false');
  els.fruitNumbers.children[1].onclick();
  assert.equal(els.confirmFruit.disabled, true);
  els.selectAllFruit.onclick();
  assert.equal(els.confirmFruit.disabled, false);
  els.fruitTypes.children[0].onclick();
  assert.equal(els.fruitNumbers.children[1].hidden, true);
  assert.deepEqual(paints.at(-1), ['f1']);
  els.clearFruit.onclick();
  assert.deepEqual(paints.at(-1), []);
  assert.equal(els.confirmFruit.disabled, true);
});
