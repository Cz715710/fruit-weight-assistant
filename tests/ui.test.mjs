import test from 'node:test';
import assert from 'node:assert/strict';
import { createWriter } from '../web/ui/api.js';
import { report, showReference } from '../web/ui/views.js';
import { panel, content } from './report-panel.mjs';
import {
  currentCapture,
  guidance,
  diameterOnStraightEdge,
  lineSubmission,
  estimateFromTurn,
  referenceRequest,
  result,
  closeRequest,
  moveLine,
  measurementNotes, scaleHint, repeatEstimate,
} from '../web/ui/domain.js';
import { practiceCapture, card } from '../web/ui/practice.js';

const config = {
  reference_input_version: 'v2',
  reference_vision_signature: 'new',
  mass_pair: { available: true, categories: ['apple'], policy_version: 'p2' },
};
const line = [
  [15, 20],
  [101, 22],
];
function fixture() {
  const obs = {
    ...config,
    capture_token: 'new-photo',
    reference_options: [{ id: 'edge', measurement_line: line }],
    reference_assist: {
      guided: true,
      source: 'deepseek',
      reference_id: 'edge',
      selection_revision: 3,
      capture_token: 'new-photo',
      reference_input_version: 'v2',
      placement: 'same_surface',
      spec: { length_mm: 80 },
    },
  };
  return { status: 'need_reference', reference_policy: 'deepseek', observations: [obs] };
}
test('a thin straight edge cannot confirm a pending diameter from a saved conversation', () => {
  const assist = { label: '下方硬币', source: 'deepseek', needs_confirmation: true };
  const edge = { measurement_scope: 'visible_outline', part_kind: 'tray_rim',
    measurement_line: [[20, 210], [30, 10]], polygon: [[16, 210], [26, 10], [34, 10], [24, 210]] };
  assert.ok(diameterOnStraightEdge(assist, edge));
  assert.ok(diameterOnStraightEdge({ ...assist, label: '瓶盖外径' }, edge));
  assert.ok(!diameterOnStraightEdge({ ...assist, label: '硬币旁的盒子长边' }, edge));
  assert.ok(!diameterOnStraightEdge({ ...assist, source: 'manual_coin' }, edge));
  assert.ok(!diameterOnStraightEdge(assist, { ...edge, part_kind: 'diameter' }));
});
test('only an affirmative request in this new message can skip the separate button', () => {
  const order = fixture();
  const a = order.observations[0].reference_assist;
  a.dialogue_id = 'current';
  a.guidance = { id: 3, reference_id: 'edge', dialogue_id: 'current', message: '直接估重', estimate_requested: true };
  assert.equal(estimateFromTurn(order, config, '直接估重'), true);
  for (const message of [undefined, '', '先不要估重']) assert.equal(estimateFromTurn(order, config, message), false);
  for (const change of [{ needs_confirmation: true }, { needs_clarification: true },
    { placement: 'different_surface' }, { selection_revision: 4 }, { dialogue_id: 'other' }]) {
    const testOrder = structuredClone(order);
    Object.assign(testOrder.observations[0].reference_assist, change);
    assert.equal(estimateFromTurn(testOrder, config, '直接估重'), false);
  }
});
test('only the newest observation and current vision contract can be used', () => {
  for (const patch of [
    { reference_vision_signature: 'old' },
    { reference_input_version: 'v1' },
    { capture_token: '' },
  ]) {
    const order = fixture();
    order.observations.push({ ...order.observations[0], ...patch });
    assert.equal(currentCapture(order, config), null);
    assert.throws(() => referenceRequest(order, config));
  }
  const legacy = { ...fixture(), reference_policy: 'manual' };
  assert.equal(currentCapture(legacy, config), null);
});
test('ambiguous, stale, unverified or off-plane measurements cannot be submitted', () => {
  for (const patch of [
    { source: 'legacy' },
    { guided: false },
    { placement: 'different_surface' },
    { placement: 'unknown' },
    { capture_token: 'old' },
    { reference_input_version: 'old' },
    { needs_confirmation: true },
    { needs_clarification: true },
    { reference_id: 'missing' },
    { selection_revision: null },
    { measured_length_mm: 0 },
  ]) {
    const order = fixture();
    Object.assign(order.observations[0].reference_assist, patch);
    assert.ok(!guidance(order, config).length);
    assert.throws(() => referenceRequest(order, config));
  }
});
test('a confirmed lookup and a stated length have different acknowledgements', () => {
  const order = fixture(),
    base = { capture_token: 'new-photo', reference_id: 'edge', selection_revision: 3 };
  assert.deepEqual(referenceRequest(order, config), { ...base, confirmed_spec: true, auto_spec: true });
  order.observations[0].reference_assist.measured_length_mm = 82;
  assert.deepEqual(referenceRequest(order, config), base);
});
test('a rejected line is editable on the same capture, never an automatic weight confirmation', () => {
  const order = fixture(), obs = order.observations[0], assist = obs.reference_assist;
  Object.assign(obs, { image_width: 400, image_height: 800 });
  const draft = [[130, 120], [222, 170]];
  assist.guidance = { id: 3, reference_id: 'edge', adjustment_rejected: true, draft_line: draft,
    message: '直接估重', estimate_requested: true };
  const { draftLine } = guidance(order, config);
  assert.deepEqual(draftLine, draft);
  assert.equal(estimateFromTurn(order, config, '直接估重'), false);
  assert.throws(() => referenceRequest(order, config));
  assert.throws(() => referenceRequest(order, config, 2));
  assert.equal(referenceRequest(order, config, 3).reference_id, 'edge');
  assert.equal(lineSubmission(draftLine, draft), null);
  assert.equal(lineSubmission(draftLine.slice().reverse(), draft), null);
  assert.equal(lineSubmission([[10, 10], [12, 12]], draft), null);
  draftLine[1][0] += 5;
  assert.equal(draft[1][0], 222);
  assert.deepEqual(lineSubmission(draftLine, draft), { line: draftLine, draw_new: true });
  assert.deepEqual(lineSubmission(draftLine, null), { line: draftLine });
  delete assist.reference_id;
  assert.deepEqual(guidance(order, config).draftLine, draft);
  assert.throws(() => referenceRequest(order, config, 3));
});
test('stale, malformed or off-photo rejected drafts cannot reappear', () => {
  const order = fixture(), obs = order.observations[0], assist = obs.reference_assist;
  Object.assign(obs, { image_width: 400, image_height: 800 });
  for (const patch of [
    { id: 2 }, { adjustment_rejected: false }, { draft_line: [] }, { draft_line: [[0, 2], [1, 2]] },
    { draft_line: [[0, 2], [1, 800]] }, { draft_line: [[-1, 0], [20, 20]] },
    { draft_line: [[0, 0], [Infinity, 30]] }, { draft_line: [[0, null], [10, 20]] },
  ]) {
    assist.guidance = { id: 3, adjustment_rejected: true, draft_line: line, ...patch };
    assert.equal(guidance(order, config).draftLine, null);
  }
  assist.guidance = { id: 3, adjustment_rejected: true, draft_line: line };
  assist.capture_token = 'other';
  assert.equal(guidance(order, config).draftLine, undefined);
});
test('editing a rejected draft hides the old size and selectable answers until cancellation', (t) => {
  const documentBefore = globalThis.document;
  t.after(() => {
    if (documentBefore === undefined) delete globalThis.document;
    else globalThis.document = documentBefore;
  });
  const nodes = new Map();
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, {
      children: [], classList: { toggle() {} }, append() {}, replaceChildren() {}, removeAttribute() {},
      querySelector(selector) { return get(id + ' ' + selector); },
    });
    return nodes.get(id);
  }
  globalThis.document = { body: { dataset: {} }, getElementById: get };
  const order = fixture(), obs = order.observations[0], assist = obs.reference_assist;
  Object.assign(obs, { image_width: 400, image_height: 800 });
  assist.guidance = { id: 3, adjustment_rejected: true, draft_line: [[120, 45], [236, 44]],
    reply: '请把端点移到外缘。', choices: ['是的', '不是'] };
  const data = guidance(order, config);
  showReference(order, data, data.draftLine, true, true);
  assert.equal(get('referenceSize').textContent, '');
  assert.equal(get('confirmScale').textContent, '确认新标线');
  assert.equal(get('reply').textContent, assist.guidance.reply);
  for (const id of ['confirmPlane', 'confirmEdge', 'chatForm', 'sceneChoices', 'quickReplies', 'spec'])
    assert.equal(get(id).hidden, true, id);
  assert.equal(get('undoLine').textContent, '取消调整');
  showReference(order, data, null, true, true);
  assert.equal(get('referenceSize').textContent, '80 mm');
  assert.equal(get('quickReplies').hidden, true);
  assert.equal(get('confirmScale').textContent, '确认尺寸并估重');
  assert.equal(get('chatForm').hidden, false);
  assert.equal(get('undoLine').hidden, true);
  delete assist.reference_id;
  const empty = guidance(order, config);
  showReference(order, empty, empty.draftLine, true, true);
  assert.equal(get('measurement').hidden, false);
  assert.equal(get('undoLine').textContent, '取消标线');
  showReference(order, empty, null, true, true);
  assert.equal(get('measurement').hidden, true);
  assert.equal(get('confirmScale').hidden, true);
  assert.equal(get('referenceTools').hidden, false);
});
test('only approved projections on the selected line can be submitted', () => {
  const order = fixture(),
    a = order.observations[0].reference_assist;
  a.placement = 'different_surface';
  a.plane = {
    reference_id: 'edge',
    measurement_line: line,
    original_mm: 120,
    equivalent_mm: 114,
    geometry: { gap_mm: 20 },
    confirmed: false,
  };
  assert.throws(() => referenceRequest(order, config));
  a.plane.confirmed = true;
  assert.equal(guidance(order, config).length, 114);
  assert.deepEqual(referenceRequest(order, config), {
    reference_id: 'edge',
    capture_token: 'new-photo',
    selection_revision: 3,
    confirmed_plane: true,
  });
  a.plane.measurement_line = line.slice().reverse();
  assert.throws(() => referenceRequest(order, config));
});
function draft() {
  return {
    mode: 'real',
    status: 'awaiting_choice',
    primary_shape: 'smart',
    reference_policy: 'deepseek',
    draft: { stage: 'first', prediction_g: 100 },
    top_evidence: {
      analysis_source: 'auto_model',
      instances: [{ label: 'apple' }],
      quality: { focus_ok: true, exposure_ok: true },
      reference: { ...config, length_mm: 80, scale_mm_per_px: 0.3, measurement_line: line },
    },
  };
}
test('a rejected supplementary view preserves the first pair and an accepted side replaces it', () => {
  const order = draft();
  order.followups_used = 1;
  order.views = [{ image_index: 1, used: true }, { stage: 'side', image_index: 2, used: false }];
  order.observations = [{ stage: 'side', accepted: false }];
  order.mass_route = { status: 'estimated', token: 'saved', reference_confirmed: true,
    policy_version: 'p2', prediction_g: 200, models: [{ prediction_g: 150 }, { prediction_g: 250 }] };
  assert.deepEqual(result(order, config), { weight: 200, token: 'saved' });
  assert.equal(measurementNotes(order, 200), '侧面照未采用，仍按首图估重。 本次估重可能有偏差，建议用秤复核。');
  order.views[1].used = true;
  order.draft.stage = 'side';
  assert.deepEqual(result(order, config), { weight: 100 });
  assert.equal(measurementNotes(order, 100), '');
});
test('a large spread prompts a simple weight check in live and saved results', () => {
  const order = draft();
  order.views = [{ image_index: 1, reference: { part_kind: 'edited_edge', label: '旧版 1 元硬币' } }];
  order.mass_route = { status: 'estimated', prediction_g: 207.05,
    models: [{ prediction_g: 159.66 }, { prediction_g: 254.43 }] };
  const check = '本次估重可能有偏差，建议用秤复核。';
  assert.equal(measurementNotes(order, 207.05), check);
  assert.equal(measurementNotes(order, 216), '');
  order.status = 'locked';
  order.locked_evidence = { mass_route: order.mass_route };
  delete order.mass_route;
  assert.equal(measurementNotes(order, 207.05), check);
  order.status = 'verified';
  order.truth_g = null;
  assert.equal(measurementNotes(order, 207.05), check);
  order.truth_g = 207.5;
  assert.equal(measurementNotes(order, 207.05), '');
  order.status = 'locked';
  delete order.truth_g;
  order.locked_evidence.mass_route.models = [{ prediction_g: 208.1 }, { prediction_g: 206 }];
  assert.equal(measurementNotes(order, 207.05), '');
});
test('supplementary photo notes are limited to the current estimate', () => {
  for (const stage of ['side', 'oblique']) {
    const order = draft();
    order.observations = [{ stage, accepted: false }];
    assert.match(measurementNotes(order, 100), stage === 'side' ? /侧面照未采用/ : /斜角照仅供核对/);
    order.status = 'locked';
    assert.equal(measurementNotes(order, 100), '');
  }
});
test('current and historical reports omit correction badges and internal 3D calculations', async (t) => {
  const get = panel(t);
  const mass_route = { status: 'estimated', prediction_g: 100,
    perspective: { method: 'coin_cone_v1', diameter_mm: 65.4 } };
  const views = [{ stage: 'first', image_index: 1, used: true,
    reference: { label: '盒盖', measurement_line: line, length_mm: 72,
      plane: { confirmed: true, original_mm: 80 } } }];
  for (const evidence of [{ mass_route }, { views }]) {
    for (const status of ['awaiting_choice', 'locked', 'verified']) {
      const order = { ...draft(), species: 'apple', status, prediction_g: 100,
        ...(status === 'awaiting_choice' ? evidence : { locked_evidence: evidence }) };
      if (status === 'verified') order.truth_g = 104;
      order.draft.instances = [{ instance_id: 'i1', weight_g: 100,
        dimensions_mm: { major: 69, minor: 65, thickness: 61.2 } }];
      report(order, 100);
      assert.equal(get('resultTitle').textContent, '整单估重');
      assert.equal(get('summary').textContent, '苹果 · 1 颗');
      assert.equal(get('resultNote').hidden, true);
      const details = get('fruits').children[0];
      details.open = true;
      await details.ontoggle();
      assert.match(content(details), /约 69 × 65 × 61.2 mm/);
      assert.match(content(details), /查看照片表面/);
      assert.doesNotMatch(content(details), /校正|换算|轮廓推算|等效果径|绿色形状|推算厚度|旋转视角/);
    }
  }
  report({ mode: 'practice', views, mass_route }, 100);
  assert.equal(get('resultTitle').textContent, '练习估重');
  assert.equal(get('resultNote').hidden, true);
});
test('only distant flattened circles give a framing prompt', () => {
  const rim = { part_kind: 'diameter', measurement_line: [[10, 40], [90, 40]],
    polygon: Array.from({ length: 48 }, (_, i) =>
      [50 + 40 * Math.cos(i*Math.PI/24), 40 + 30 * Math.sin(i*Math.PI/24)]) };
  assert.match(scaleHint(rim, [{ box: [160, 100, 230, 170] }]), /正上方/);
  assert.equal(scaleHint(rim, [{ box: [10, 10, 90, 90] }]), '');
});
test('median ignores duplicate shots, practice and unsaved estimates', () => {
  const shot = (id, weight) => ({ mode: 'real', species: 'apple', status: 'locked', repeat_photo: id, prediction_g: weight });
  const rows = [shot('a', 120), shot('b', 500), shot('b', 500), { ...shot('c', 180), mode:'practice' },
    { ...shot('d', 160), status:'awaiting_choice' }];
  assert.deepEqual(repeatEstimate(rows), { count: 2 });
  rows.push(shot('e', 160));
  assert.equal(repeatEstimate(rows).median, 160);
  rows.push(shot('f', 170));
  assert.equal(repeatEstimate(rows).median, 165);
});
test('a current eligible route must be saved with its own token', () => {
  const order = draft();
  assert.deepEqual(result(order, config), { route: true });
  assert.throws(() => closeRequest(order, config));
  order.mass_route = {
    status: 'estimated',
    token: 'accepted',
    reference_confirmed: true,
    policy_version: 'p2',
    prediction_g: 110,
  };
  assert.equal(result(order, config).weight, 110);
  assert.equal(closeRequest(order, config).mass_route_token, 'accepted');
  order.mass_route.policy_version = 'p1';
  assert.throws(() => closeRequest(order, config));
  order.mass_route.status = 'interval_unresolved';
  assert.deepEqual(result(order, config), { blocked: true });
});
test('multi-fruit results cannot adopt an old routed weight or a stale reference', () => {
  const order = draft();
  order.top_evidence.instances = [{ label: 'orange' }, { label: 'orange' }];
  order.mass_route = { status: 'estimated', token: 'other', prediction_g: 500 };
  assert.deepEqual(result(order, config), { weight: 100 });
  assert.deepEqual(closeRequest(order, config), { currency: 'CNY' });
  order.top_evidence.reference.reference_vision_signature = 'old';
  assert.throws(() => closeRequest(order, config));
  assert.equal(result({ ...order, status: 'locked', prediction_g: 95 }, config).weight, 95);
});
test('dragging respects both image boundaries, never mutating the original', () => {
  assert.deepEqual(moveLine(line, null, 60, -90, 121, 110), [
    [34, 0],
    [120, 2],
  ]);
  assert.deepEqual(moveLine(line, 0, -40, 110, 121, 110), [
    [0, 109],
    [101, 22],
  ]);
  assert.deepEqual(line, [
    [15, 20],
    [101, 22],
  ]);
});
test('practice geometry cannot be used for a real capture or the wrong image size', () => {
  const canvas = { width: 1254, height: 1254, toDataURL: () => '' };
  const order = { mode: 'practice', species: 'orange' };
  assert.equal(practiceCapture(order, canvas, card.measurement_line).evidence.instances.length, 5);
  assert.throws(() => practiceCapture({ ...order, mode: 'real' }, canvas, line));
  assert.throws(() => practiceCapture(order, { ...canvas, height: 800 }, line));
});
test('an uncertain write blocks other writes and retries once with the same id', async () => {
  for (const failure of [new Error('lost'), { status: 503, data: { retryable: true } }]) {
    const requests = [];
    const writer = createWriter(async (url, body) => {
      requests.push(body);
      if (requests.length === 1) throw failure;
      return 'success';
    });
    await assert.rejects(writer.post('/api/orders', { mode: 'real' }, (v) => v));
    assert.throws(() => writer.post('/other', {}, () => {}));
    assert.equal(await writer.retry(), 'success');
    assert.ok(requests[0].request_id);
    assert.deepEqual(requests[1], requests[0]);
    assert.equal(writer.pending, false);
  }
});
test('capture requiring reference continues on the stored order, without recapture', async () => {
  const urls = [];
  const writer = createWriter(async (url) => {
    urls.push(url);
    if (url.endsWith('/capture')) throw { status: 422, data: { order_state: 'need_reference' } };
    return fixture();
  });
  assert.equal(await writer.post('/api/orders/abc/capture', {}, (o) => o.status), 'need_reference');
  assert.deepEqual(urls, ['/api/orders/abc/capture', '/api/orders/abc']);
  assert.equal(writer.pending, false);
});
