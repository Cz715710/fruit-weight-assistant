import test from 'node:test';
import assert from 'node:assert/strict';
import {
  recordState, filterRecords, usedViews, firstReference, referenceLength, verificationRequest,
} from '../web/ui/domain.js';
import { fruitSelection } from '../web/ui/fruit-picker.js';

const locked = { mode: 'real', species: 'orange', status: 'locked', prediction_g: 123.45, updated_at: 'v1' };
const verified = { ...locked, status: 'verified', order_id: 'Shop-A', truth_g: 130 };

test('filters combine mode, progress, common fruit names and record name', () => {
  const pending = { mode: 'real', species: 'auto', detected_species: 'orange', status: 'awaiting_choice' };
  const demo = { ...locked, mode: 'practice' };
  const rows = [pending, demo, locked, verified, { ...locked, status: 'stopped' }];
  assert.deepEqual(filterRecords(rows, 'real', 'pending', ' 桔子 '), [pending]);
  assert.deepEqual(filterRecords(rows, 'practice', 'saved', '橘子'), [demo]);
  assert.deepEqual(filterRecords(rows, 'real', 'saved', ''), [locked, verified]);
  assert.deepEqual(filterRecords(rows, 'all', 'verified', 'shop-a'), [verified]);
  assert.equal(recordState(pending), '待继续');
  assert.equal(recordState(verified), '已实称');
  assert.equal(recordState({ status: 'need_reference', fruit_selection_required: true }), '待选择水果');
});

test('locked first-view dimensions do not use a later discarded or corrected view', () => {
  const ref = { length_mm: 158, plane: { confirmed: true, original_mm: 165 } };
  const first = { used: true, stage: 'first', image_index: 1, reference: ref };
  const stored = [{ ...first, used: false, reference: {} }, { ...first, stage: 'oblique' }, first];
  const order = { ...locked, locked_evidence: { views: stored }, views: [{ ...first, reference: {} }] };
  assert.deepEqual(usedViews(order), [first]);
  assert.equal(firstReference(order), ref);
  assert.equal(referenceLength(ref), 165);
  assert.equal(referenceLength({ length_mm: 47, plane: { original_mm: 50 } }), 47);
});

test('verification accepts only saved real orders and a positive net with centigram precision', () => {
  for (const o of [{ ...locked, mode: 'practice' }, { ...locked, status: 'awaiting_choice' }])
    assert.throws(() => verificationRequest(o, 125, 0));
  for (const [g, t] of [[NaN, 0], [100001, 0], [1.111, 0], [1, -1], [1, 1], [1, 2], [9, 0.002]])
    assert.throws(() => verificationRequest(locked, g, t));
  assert.deepEqual(verificationRequest(locked, 135.01, 10), {
    gross_g: 135.01, tare_g: 10, tare_measured: true,
    verification_source: 'independent_scale', expected_updated_at: 'v1',
  });
  for (const reason of [undefined, ' x ', '长'.repeat(201)])
    assert.throws(() => verificationRequest(verified, 131, 0, reason));
  assert.equal(verificationRequest(verified, 131, 0, '  已去皮  ').reason, '已去皮');
  assert.equal(verified.prediction_g, 123.45);
  assert.equal(verified.truth_g, 130);
});

test('resume only a valid selection from this exact photo and keep a deliberately empty choice', () => {
  const obs = { capture_token: 'new', fruit_selection_required: true, detected_instances: [
    { id: 'i1', label: 'apple' }, { id: 'i2', label: 'orange' },
    { id: 'i3', label: 'orange', truncated: true },
  ] };
  const restore = (ids, token = 'new') => fruitSelection(obs, 'apple', { token, label: 'orange', ids });
  assert.deepEqual(restore(['i2']).request(obs).instance_ids, ['i2']);
  assert.deepEqual(restore(['i2'], 'old').request(obs).instance_ids, ['i1']);
  assert.deepEqual(restore(['i2', 'i3']).request(obs).instance_ids, ['i1']);
  assert.deepEqual(restore(['i1', 'i2']).request(obs).instance_ids, ['i1']);
  assert.throws(() => restore([]).request(obs));
});
