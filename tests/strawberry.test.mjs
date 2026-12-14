import test from 'node:test';
import assert from 'node:assert/strict';
import { closeRequest, fruit, result, routeEligible } from '../web/ui/domain.js';
import { report } from '../web/ui/views.js';
import { settings } from '../web/ui/settings.js';
import { panel, content } from './report-panel.mjs';

const config = {
  reference_input_version: 'v2',
  reference_vision_signature: 'current',
  mass_pair: { available: true, categories: ['apple', 'strawberry'] },
};
function fixture() {
  return {
    mode: 'real', species: 'strawberry', primary_shape: 'smart', reference_policy: 'deepseek',
    status: 'awaiting_choice',
    top_evidence: {
      analysis_source: 'auto_model', quality: { focus_ok: true, exposure_ok: true },
      reference: { ...config, measurement_line: [[13, 60], [105, 62]], length_mm: 30, scale_mm_per_px: .32 },
      instances: [{ label: 'strawberry' }],
    },
    draft: {
      primary_shape: 'strawberry_power', stage: 'first', prediction_g: 16, range_g: [12, 20],
      density: { value_g_ml: null },
      instances: [{
        weight_g: 16, dimensions_mm: { major: 37.5, minor: 28.3, thickness: null },
        shapes: { strawberry_power: { volume_ml: null, outside_training_range: false } },
      }],
    },
  };
}

test('an identified strawberry uses the current two-axis estimate and no previous mass token', () => {
  const order = fixture();
  order.mass_route = { status: 'estimated', prediction_g: 175, token: 'old', reference_confirmed: true };
  for (const species of ['strawberry', 'auto']) {
    order.species = species;
    assert.equal(fruit(order), '草莓');
    assert.equal(routeEligible(order, config), false);
    assert.deepEqual(result(order, config), { weight: 16 });
    assert.deepEqual(closeRequest(order, config), { currency: 'CNY' });
  }
  order.top_evidence.reference.reference_vision_signature = 'old';
  assert.deepEqual(result(order, config), { blocked: true });
  assert.throws(() => closeRequest(order, config));
});

test('berry details show only the measured axes and never offer an invented mesh or extra views', (t) => {
  const get = panel(t), order = fixture();
  report(order, 16);
  assert.match(get('summary').textContent, /草莓 · 1 颗。整单粗估范围 12 至 20 克/);
  assert.equal(get('resultNote').hidden, true);
  for (const id of ['side', 'oblique', 'angles']) assert.equal(get(id).hidden, true);
  const facts = content(get('fruits'));
  assert.match(facts, /长径 37.5 mm · 短径 28.3 mm/);
  assert.doesNotMatch(facts, /体积|密度|三维|—|厚度|置信|已标定/);
  const second = structuredClone(order.draft.instances[0]);
  second.shapes.strawberry_power.outside_training_range = true;
  order.draft.instances.push(second);
  order.draft.outside_training_range = true;
  order.draft.range_g = [null, 60];
  report(order, 32);
  assert.match(get('summary').textContent, /草莓 · 2 颗，平均每颗 16 克/);
  assert.doesNotMatch(get('summary').textContent, /粗估范围|样本|复核/);
  assert.doesNotMatch(content(get('fruits')), /样本|复核/);
  assert.equal(get('resultNote').hidden, false);
  assert.equal(get('resultNote').textContent, '本次估重可能有偏差，建议用秤复核。');
});

test('a strawberry range warning survives old per-fruit records until a scale reading exists', (t) => {
  const get = panel(t);
  for (const legacy of [false, true]) {
    const order = fixture();
    if (legacy) order.draft.instances[0].shapes.strawberry_power.outside_training_range = true;
    else order.draft.outside_training_range = true;
    for (const status of ['awaiting_choice', 'locked', 'verified']) {
      order.status = status;
      report(order, 16);
      assert.equal(get('resultNote').hidden, false);
      assert.equal(get('resultNote').textContent, '本次估重可能有偏差，建议用秤复核。');
    }
    order.truth_g = 17;
    report(order, 16);
    assert.equal(get('resultNote').textContent, '');
    assert.equal(get('resultNote').hidden, true);
    assert.equal(get('delta').textContent, '估低 1 克');
  }
});

test('selecting strawberry clears the previous cultivar and hides density choices', (t) => {
  const get = panel(t), previous = globalThis.Option;
  t.after(() => {
    if (previous === undefined) delete globalThis.Option;
    else globalThis.Option = previous;
  });
  globalThis.Option = class {
    constructor(label, value) { this.label = label; this.value = value; }
  };
  const fields = get('optionsForm').elements = {
    species: get('species'), density: get('density'), expanded: get('expanded'), namedItem: get,
  };
  Object.assign(fields.density, {
    replaceChildren(first) { this.options = [first]; this.value = first.value; },
    add(option) { this.options.push(option); },
  });
  const app = settings();
  app.sync({ density_catalog: { choices: [
    { id: 'a', species: 'apple', cultivar: '富士' },
    { id: 'b', species: 'strawberry', cultivar: '未校验条目' },
  ] } });
  fields.species.value = 'auto';
  fields.species.onchange();
  assert.deepEqual(fields.density.options.map((o) => o.value), ['', 'a']);
  fields.density.value = 'a';
  fields.species.value = 'strawberry';
  fields.species.onchange();
  assert.equal(fields.density.value, '');
  assert.equal(fields.density.parentElement.hidden, true);
  assert.equal(fields.expanded.parentElement.hidden, true);
  fields.species.value = 'auto';
  fields.species.onchange();
  assert.equal(fields.density.parentElement.hidden, false);
  assert.equal(fields.expanded.parentElement.hidden, false);
});
