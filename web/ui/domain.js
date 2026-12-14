// Pure domain rules. Rendering and transport deliberately have no authority to select references.
export const latest = (order) => order?.observations?.at(-1);
export const saved = (order) => ['locked', 'verified'].includes(order?.status);
// Detector IDs keep their original photo number when the shopper chooses a subset.
export function fruitNumber(item, index) {
  const match = /^i([1-9]\d?)$/.exec(item.instance_id ?? item.id ?? '');
  return match ? Number(match[1]) : index + 1;
}
export const species = {
  apple: '苹果',
  orange: '柑橘',
  banana: '香蕉',
  strawberry: '草莓',
  pear: '梨',
  mango: '芒果',
  grape: '葡萄',
  peach: '桃',
  watermelon: '西瓜',
  lemon: '柠檬',
};
export const isStrawberry = (order) =>
  order?.draft?.primary_shape === 'strawberry_power' || order?.species === 'strawberry' ||
  (order?.species === 'auto' && (order.detected_species ?? latest(order)?.detected_species) === 'strawberry');
export const fruit = (order) =>
  isStrawberry(order) ? species.strawberry :
    species[order?.species] || species[order?.detected_species ?? latest(order)?.detected_species] || '水果';
export const number = (n) =>
  Number.isFinite(n) ? n.toLocaleString('zh-CN', { maximumFractionDigits: 2 }) : '—';
export const lengthText = (mm) => (Number.isFinite(mm) && mm > 0 ? number(mm) + ' mm' : '');
// Preserve the original physical dimension on every image. The equivalent
// length is only a derived input for the estimator.
export function referenceLength(ref) {
  const plane = ref?.plane;
  return plane?.confirmed && plane.original_mm > 0 ? plane.original_mm : ref?.length_mm;
}
export function usedViews(order) {
  const views = (saved(order) && order.locked_evidence?.views) || order.views || [];
  return views.filter(v => v.used === true && v.stage !== 'oblique');
}
export function firstReference(order) {
  return usedViews(order).find(v => v.image_index === 1)?.reference ??
    (saved(order) ? order.locked_evidence?.reference : null) ?? order.draft?.reference;
}
export function recordState(order) {
  if (order.status === 'verified') return '已实称';
  if (saved(order)) return '已保存';
  if (order.status === 'need_reference')
    return latest(order)?.fruit_selection_required || order.fruit_selection_required ? '待选择水果' : '待确认参照';
  return { stopped: '已结束', open: '待拍照', awaiting_choice: '待继续', need_alignment: '待核对' }[order.status] ||
    '待重拍';
}
export function filterRecords(orders, mode, state, search) {
  const query = search.trim().toLowerCase().replace(/橘子|桔子|橙子/g, '柑橘');
  return orders.filter(o => {
    if (mode !== 'all' && o.mode !== mode) return false;
    if (state === 'pending' && (saved(o) || o.status === 'stopped')) return false;
    if (state === 'saved' && !saved(o)) return false;
    if (state === 'verified' && o.status !== 'verified') return false;
    if (!query) return true;
    return [fruit(o), o.order_id, recordState(o)].some(s =>
      s?.toLowerCase().replace(/橘子|桔子|橙子/g, '柑橘').includes(query));
  });
}

export function verificationRequest(order, gross, tare, reason) {
  if (!saved(order) || order.mode !== 'real') throw new Error('请先保存实拍估重。');
  const valid = n => Number.isFinite(n) && n >= 0 && n <= 100000 &&
    Math.abs(n * 100 - Math.round(n * 100)) < 1e-7;
  if (!valid(gross) || !valid(tare) || gross <= tare)
    throw new Error('秤读数应大于容器重量，最多保留两位小数。');
  const editing = order.status === 'verified';
  if (editing && (!reason || reason.trim().length < 2 || reason.trim().length > 200))
    throw new Error('请填写 2 至 200 字的更正原因。');
  return {
    gross_g: gross, tare_g: tare, tare_measured: true, verification_source: 'independent_scale',
    ...(order.updated_at ? { expected_updated_at: order.updated_at } : {}),
    ...(editing ? { reason: reason.trim() } : {}),
  };
}
export const stageName = { first: '首图', side: '侧面', oblique: '斜角' };
export function imageIndex(order, obs = latest(order)) {
  return (
    obs?.image_index ??
    obs?.photo_index ??
    order.views?.find((v) => v.stage === obs?.stage)?.image_index ??
    1
  );
}
export function currentCapture(order, config) {
  const obs = latest(order);
  return order?.status === 'need_reference' &&
    order.reference_policy === 'deepseek' &&
    obs?.capture_token &&
    config.reference_input_version &&
    config.reference_vision_signature &&
    obs.reference_input_version === config.reference_input_version &&
    obs.reference_vision_signature === config.reference_vision_signature
    ? obs
    : null;
}
// A declined line is editable geometry only. Never make it a candidate or attach a size.
function draftForCapture(assist, obs) {
  const turn = assist.guidance;
  const line = turn?.draft_line;
  if (turn?.adjustment_rejected !== true || !turn.id || turn.id !== assist.selection_revision ||
      !Array.isArray(line) || line.length !== 2 ||
      !line.every((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite) &&
        p[0] >= 0 && p[0] < obs.image_width && p[1] >= 0 && p[1] < obs.image_height) ||
      Math.hypot(line[0][0] - line[1][0], line[0][1] - line[1][1]) < 8) return null;
  return line.map((p) => [...p]);
}
export function lineSubmission(line, draft) {
  if (!line || Math.hypot(line[0][0] - line[1][0], line[0][1] - line[1][1]) < 8) return null;
  if (!draft) return { line };
  // Moving a handle back to its starting point, or swapping handles, isn't a correction.
  const same = ([x, y], p) => x === p[0] && y === p[1];
  if ([0, 1].some((i) => same(line[0], draft[i]) && same(line[1], draft[1 - i]))) return null;
  return { line, draw_new: true };
}
// A stored dialogue may name a round object while its unconfirmed candidate
// is just a narrow strip along an edge. Never infer a replacement dimension.
export function diameterOnStraightEdge(assist, item) {
  if (!assist?.needs_confirmation || assist.source !== 'deepseek' ||
      !/(?:硬币|直径|外径|[一1五5]\s*[元角])$/.test(assist.label?.trim() || '') ||
      item?.measurement_scope !== 'visible_outline' || item.part_kind === 'diameter' ||
      item.polygon?.length !== 4 || item.measurement_line?.length !== 2) return false;
  const [[x, y], [u, v]] = item.measurement_line;
  const dx = u - x, dy = v - y, squared = dx * dx + dy * dy;
  // Signed distances normal to the line, in units of line length.
  return squared > 0 && item.polygon.every(([a, b]) =>
    Math.abs(dx * (b - y) - dy * (a - x)) < .06 * squared);
}
export function guidance(order, config) {
  const obs = currentCapture(order, config),
    a = obs?.reference_assist;
  if (
    !a?.guided ||
    a.reference_input_version !== obs.reference_input_version ||
    a.capture_token !== obs.capture_token
  )
    return {};
  const item =
    ['deepseek', 'manual_coin'].includes(a.source) && a.selection_revision && a.reference_id
      ? obs.reference_options?.find((o) => o.id === a.reference_id && o.measurement_line?.length === 2)
      : null;
  const component = a.component_spec;
  const matchingPart =
    component &&
    component.reference_id === item?.id &&
    a.lookup_status === 'verified' &&
    JSON.stringify(component.measurement_line) === JSON.stringify(item?.measurement_line);
  const plane =
    item &&
    a.placement === 'different_surface' &&
    !a.needs_confirmation &&
    !a.needs_clarification &&
    a.plane?.reference_id === item.id &&
    a.plane?.geometry &&
    JSON.stringify(a.plane.measurement_line) === JSON.stringify(item.measurement_line) &&
    Number.isFinite(a.plane.equivalent_mm) &&
    a.plane.equivalent_mm > 0 &&
    a.plane.equivalent_mm <= 3000
      ? a.plane
      : null;
  const length =
    plane?.confirmed === true
      ? plane.equivalent_mm
      : (a.measured_length_mm ?? (matchingPart ? component.length_mm : a.spec?.length_mm));
  return {
    assist: a,
    draftLine: draftForCapture(a, obs),
    item,
    plane,
    originalLength: item && a.placement === 'different_surface' &&
      a.plane?.reference_id === item.id &&
      JSON.stringify(a.plane.measurement_line) === JSON.stringify(item.measurement_line)
      ? a.plane.original_mm : null,
    length:
      item &&
      !a.needs_confirmation &&
      !a.needs_clarification &&
      (a.placement === 'same_surface' || plane?.confirmed === true) &&
      Number.isFinite(length) &&
      length > 0 &&
      length <= 3000
        ? length
        : null,
  };
}
// A past assistant message, a reload or a spoken draft must never start a measurement.
export function estimateFromTurn(order, config, message) {
  if (!message?.trim()) return false;
  const { assist, length, plane } = guidance(order, config);
  const turn = assist?.guidance;
  return !!length && !plane && !turn?.adjustment_rejected && turn?.estimate_requested === true &&
    turn.message === message.trim() && turn.id === assist.selection_revision &&
    turn.reference_id === assist.reference_id && turn.dialogue_id === assist.dialogue_id;
}
export function referenceRequest(order, config, restoredRevision) {
  const { assist, item, length, plane, draftLine } = guidance(order, config);
  if (!item || !length || (draftLine && restoredRevision !== assist.selection_revision))
    throw new Error('请先核对照片中的标线和尺寸。');
  return {
    capture_token: assist.capture_token,
    reference_id: item.id,
    selection_revision: assist.selection_revision,
    ...(plane
      ? { confirmed_plane: true }
      : assist.measured_length_mm != null
        ? {}
        : assist.component_spec
          ? { confirmed_component: true }
          : { auto_spec: true, confirmed_spec: true }),
  };
}
// A circle seen obliquely projects to an ellipse. This is a framing hint only.
// No focal length or camera pose is assumed, and the measured scale stays intact.
export function scaleHint(reference, items) {
  const rim = reference?.polygon;
  const line = reference?.measurement_line;
  if (reference?.part_kind !== 'diameter' || !Array.isArray(rim) || rim.length < 8 ||
      line?.length !== 2 || !items?.length) return '';
  const [[x, y], [u, v]] = line;
  const size = Math.hypot(x - u, y - v);
  if (!(size >= 20)) return '';
  const area = Math.abs(rim.reduce((sum, [a, b], i) => {
    const [c, d] = rim[(i + 1) % rim.length];
    return sum + a * d - b * c;
  }, 0)) / 2;
  const ratio = 4 * area / (Math.PI * size ** 2);
  if (!(ratio > 0 && ratio < 0.90)) return '';
  const distant = items.some(({ box }) => {
    if (box?.length !== 4) return false;
    const [l, t, r, b] = box;
    return Math.hypot(l + r - x - u, t + b - y - v) > 2 * Math.max(r - l, b - t);
  });
  return distant ? '圆形参照看起来偏扁，离水果也较远。把它挪到水果旁边，从正上方拍，尽量让外圈呈圆形。' : '';
}

export function repeatEstimate(records) {
  const selected = new Map();
  for (const row of records) {
    if (row.mode === 'real' && row.species === 'apple' && saved(row) && row.repeat_photo &&
        Number.isFinite(row.prediction_g) && row.prediction_g > 0 && !selected.has(row.repeat_photo))
      selected.set(row.repeat_photo, row.prediction_g);
  }
  const values = [...selected.values()].sort((a, b) => a - b);
  const n = values.length;
  if (n < 3) return { count: n };
  return {
    count: n, median: (values[Math.floor(n / 2)] + values[Math.floor((n - 1) / 2)]) / 2,
    low: values[0], high: values[n - 1],
  };
}

function needsWeightCheck(order, weight) {
  const pair = saved(order) ? order.locked_evidence?.mass_route : order.mass_route;
  const values = pair?.models?.map(m => m.prediction_g);
  // This flags disagreement only. It is not a calibrated margin of error.
  return pair?.status === 'estimated' && pair.prediction_g === weight && weight > 0 &&
    values?.length === 2 && values.every(Number.isFinite) &&
    Math.abs(values[0] - values[1]) >= 0.25 * weight;
}

export function measurementNotes(order, weight) {
  const notes = [];
  const last = latest(order);
  if (last?.accepted === false && last.stage === 'side' && order.draft?.stage === 'first')
    notes.push('侧面照未参与估重，保留首图结果。');
  if (last?.stage === 'oblique') notes.push('斜角照仅供核对，重量未变。');
  if (needsWeightCheck(order, weight)) notes.push('本次估重可能有偏差，建议用秤复核。');
  if (order.draft?.stage === 'first') {
    const hint = scaleHint(firstReference(order), order.draft.instances);
    if (hint) notes.push(hint);
  }
  return notes.join(' ');
}

export function routeEligible(order, config) {
  const top = order?.top_evidence,
    item = top?.instances?.[0],
    ref = top?.reference;
  return (
    order?.mode === 'real' &&
    !isStrawberry(order) &&
    order.primary_shape === 'smart' &&
    !order.views?.some((v) => v.image_index !== 1 &&
      !(v.used === false && ['side', 'oblique'].includes(v.stage))) &&
    order.status === 'awaiting_choice' &&
    order.draft?.stage === 'first' &&
    top?.analysis_source === 'auto_model' &&
    top.quality?.focus_ok === true &&
    top.quality?.exposure_ok === true &&
    top.instances?.length === 1 &&
    (config.mass_pair?.categories || ['apple']).includes(item.label) &&
    !item.occluded &&
    ref?.measurement_line?.length === 2 &&
    ref.length_mm > 0 &&
    ref.scale_mm_per_px > 0
  );
}
export function result(order, config) {
  if (saved(order)) return { weight: order.prediction_g };
  if (order?.status !== 'awaiting_choice' || !order.draft) return {};
  const ref = order.top_evidence?.reference;
  if (
    order.reference_policy === 'deepseek' &&
    (!ref ||
      !config.reference_input_version ||
      !config.reference_vision_signature ||
      ref.reference_input_version !== config.reference_input_version ||
      ref.reference_vision_signature !== config.reference_vision_signature)
  )
    return { blocked: true };
  // The berry fit returns its own mass directly. A generic mass route cannot override it.
  if (isStrawberry(order)) return { weight: order.draft.prediction_g };
  const route = order.mass_route;
  if (route?.status === 'interval_unresolved') return { blocked: true };
  if (routeEligible(order, config)) {
    if (
      route?.policy_version === config.mass_pair?.policy_version &&
      route?.reference_confirmed === true &&
      !route.reference_bounds_mm &&
      route.status === 'estimated' &&
      route.token &&
      Number.isFinite(route.prediction_g)
    ) {
      return { weight: route.prediction_g, token: route.token };
    }
    if (config.mass_pair?.available) return { route: true };
    if (route) return { blocked: true };
  }
  return { weight: order.draft.prediction_g };
}
export function closeRequest(order, config) {
  const { token, weight } = result(order, config);
  if (order?.status !== 'awaiting_choice' || !(weight > 0)) throw new Error('请等待本次估重完成。');
  return { currency: 'CNY', ...(token ? { mass_route_token: token } : {}) };
}
export function moveLine(line, end, dx, dy, width, height) {
  const moved = end == null ? line : [line[end]];
  function clamp(delta, max, axis) {
    const values = moved.map((p) => p[axis]);
    return Math.max(-Math.min(...values), Math.min(delta, max - 1 - Math.max(...values)));
  }
  dx = clamp(dx, width, 0);
  dy = clamp(dy, height, 1);
  return line.map(([x, y], i) =>
    end == null || end === i ? [Math.round(x + dx), Math.round(y + dy)] : [x, y]
  );
}
