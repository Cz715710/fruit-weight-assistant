import { api, path, imageUrl } from './api.js';
import { scaleHint, measurementNotes, repeatEstimate, referenceLength, usedViews, recordState, filterRecords } from './domain.js';
import { latest, fruit, fruitNumber, isStrawberry, number, lengthText, stageName, saved, lineSubmission, diameterOnStraightEdge } from './domain.js';
import { decode, paint } from './photo.js';
import { icon } from './icons.js';

export const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const mode = (order) => (order.mode === 'practice' ? '练习' : '实拍');
function recordDate(order) {
  const date = new Date(order.created_at);
  return Number.isFinite(+date) ? date.toLocaleString('zh-CN', {
    month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit',
  }) : '';
}
const actions = ['pickFruit', 'reference', 'working', 'retake', 'report'];
export function screen(name, order, step = 0) {
  const inTask = actions.includes(name);
  document.body.dataset.screen = name;
  if (name !== 'report') $('scaleReading').textContent = '–––';
  for (const id of ['start', 'history', 'alignment', ...actions]) $(id).hidden = id !== name;
  $('workSteps').hidden = name === 'history';
  $('firstStep').textContent = name === 'pickFruit' ? '选择水果' : '拍照识别';
  Array.from($('workSteps').children).forEach((li, i) => {
    if (i === step) li.setAttribute('aria-current', 'step');
    else li.removeAttribute('aria-current');
    li.classList.toggle('complete', i < step);
    li.firstElementChild.replaceChildren(i < step ? icon('check') : String(i + 1));
  });
  $('measure').hidden = !inTask;
  $('scanner').hidden = name !== 'working';
  $('continueEstimate').hidden = true;
  $('navSetup').hidden = name === 'start' || name === 'report';
  $('navHistory').hidden = name === 'history';
  $('settings').hidden = name !== 'start';
  $('details').hidden = name !== 'report';
  $('morePhoto').hidden = !['retake', 'reference', 'pickFruit'].includes(name) || order?.mode === 'practice';
  $('keepFirst').hidden = latest(order)?.stage !== 'side' || order?.status !== 'need_reference';
  $('replace').hidden = $('restartCamera').hidden = !$('keepFirst').hidden;
  $('orderExtras').hidden = !(
    inTask &&
    name !== 'report' &&
    order &&
    !saved(order) &&
    name !== 'working' &&
    order.status !== 'stopped'
  );
  $('surfaces').hidden = true;
}
export function working(order, title, step = 0, description = '') {
  screen('working', order, step);
  $('working').querySelector('h1').textContent = title;
  $('working').querySelector('p').textContent = description;
}
function referenceChoices(assist, item, edited, redraw) {
  const visible = !$('assistant').hidden && !edited;
  const scene = visible && Array.isArray(assist?.scene_choices) ? assist.scene_choices : [];
  const refs = $('sceneChoices');
  refs.hidden = scene.length < (item ? 2 : 1);
  refs.replaceChildren(...(refs.hidden ? [] : scene.map(({ id, label }) => {
    const button = el('button');
    button.type = 'button';
    button.dataset.referenceId = id;
    button.setAttribute('aria-pressed', String(id === item?.id));
    button.setAttribute('aria-controls', 'markCanvas measurement');
    button.append(el('span', label));
    return button;
  })));

  const edge = $('edgeChoices');
  edge.hidden = $('confirmEdge').hidden && !redraw;
  // Reuse the controls and handlers when moving actions next to the question.
  const tools = $('referenceTools');
  for (const [button, host] of [
    [$('drawReference'), redraw ? edge : tools],
    [$('findAnother'), edge.hidden ? tools : edge],
  ]) {
    if (button.parentElement !== host) {
      if (button.id === 'drawReference') host.prepend(button);
      else host.append(button);
    }
  }

  const replies = $('quickReplies');
  const choices = assist?.guidance?.adjustment_rejected ? [] : assist?.guidance?.choices;
  const answers = visible && edge.hidden && $('standardChoices').hidden && $('confirmPlane').hidden &&
    Array.isArray(choices) ? [...new Set(choices.filter((s) => typeof s === 'string' && s.trim()))].slice(0, 4) : [];
  replies.hidden = answers.length < 2;
  replies.replaceChildren(...(replies.hidden ? [] : answers.map((text) => {
    const button = el('button', text);
    button.type = 'button';
    button.dataset.reply = text;
    return button;
  })));
}

function rimDetail(photo, line) {
  const [[x, y], [u, v]] = line;
  const span = Math.hypot(x - u, y - v) * 1.25;
  if (!(span > 0)) return;
  const button = el('button', null, 'rim-detail');
  button.type = 'button';
  const crop = el('canvas');
  crop.width = crop.height = 360;
  crop.getContext('2d').drawImage(photo, (x + u - span) / 2, (y + v - span) / 2, span, span, 0, 0, 360, 360);
  function expand(open) {
    button.setAttribute('aria-expanded', String(open));
    button.setAttribute('aria-label', open ? '收起参照物局部图' : '放大参照物局部图');
  }
  expand(false);
  button.onclick = () => expand(button.getAttribute('aria-expanded') !== 'true');
  button.append(crop, icon('search'));
  $('reply').prepend(button);
}

export function showReference(order, { assist, item, length, plane, originalLength, draftLine }, edited, enabled, consent, photo) {
  screen('reference', order, 1);
  const sample = order.mode === 'practice';
  const located = !draftLine && assist?.guidance?.preview_region && assist.guidance.preview_label;
  const blocked = assist?.placement === 'different_surface';
  const adjusting = edited && !sample;
  const conflict = diameterOnStraightEdge(assist, item);
  const redraw = !sample && enabled && consent && !edited && !draftLine &&
    (conflict || assist?.guidance?.redraw_required === true);
  const ready = adjusting && !!lineSubmission(edited, draftLine);
  $('measurement').hidden = !item && !located && !adjusting;
  $('measurement').classList.toggle('blocked', redraw || (blocked && !edited && !plane?.confirmed));
  $('referenceLabel').textContent =
    adjusting ? (ready ? '调整后的标线' : '待调整标线') : redraw ? '待重新标线' : assist?.label || item?.label || located || '';
  $('referenceSize').textContent = plane || (edited && !sample) ? '' : lengthText(originalLength || length);
  const choices = item && !edited && !assist?.needs_confirmation && !assist?.needs_clarification &&
    !plane && !originalLength && !length ? assist?.standard_choices || [] : [];
  $('standardChoices').hidden = !choices.length;
  $('standardChoices').replaceChildren(...choices.map((choice) => {
    const button = el('button');
    button.type = 'button';
    button.dataset.code = choice.code;
    button.append(el('span', choice.label), el('strong', lengthText(choice.length_mm)));
    return button;
  }));
  $('assistant').hidden = sample || !enabled || !consent;
  $('planeReview').hidden = !plane || !!edited;
  $('confirmPlane').hidden = $('assistant').hidden || $('planeReview').hidden || !!plane?.confirmed;
  if (plane) {
    const g = plane.geometry;
    $('planeOriginal').textContent = lengthText(plane.original_mm);
    $('planeEquivalent').textContent = '≈ ' + lengthText(plane.equivalent_mm);
    const nearer = g.direction === 'fruit_closer' ? '水果所在平面' : '参照标线';
    $('planeBasis').textContent =
      '按镜头距参照约 ' +
      number(g.camera_distance_mm / 10) +
      ' 厘米、' +
      nearer +
      '更靠近镜头约 ' +
      number(g.gap_mm / 10) +
      ' 厘米换算。';
  }
  const turns = assist?.chat_turns || [];
  const last = turns.at(-1);
  // Read-only adaptation of an older saved page. Never replay a lookup or infer a dimension.
  const pendingLookup =
    item &&
    !assist?.dialogue_id &&
    !length &&
    !assist?.needs_confirmation &&
    assist?.placement === 'same_surface' &&
    last?.reference_id === item.id &&
    /检索|搜索|查一下|帮.{0,4}[查搜]/.test(last.message);
  const reply = pendingLookup
    ? '要查这条边的尺寸，还缺具体型号。能看到物品上的品牌和型号吗？'
    : assist?.guidance?.reply;
  let editReply;
  if (adjusting) {
    editReply = ready
      ? '这条线的两端对吗？'
      : draftLine ? reply || '请拖动端点，贴合物品外沿。' : '请拉开标线的两个端点。';
  } else if (redraw && conflict) {
    editReply = '标线沿着直边，和直径对不上。请穿过圆心，标出两侧外缘。';
  } else if (draftLine) {
    editReply = item ? '已恢复之前的标线，请核对。' : '可以重新标线，或选择其他参照物。';
  }
  $('reply').textContent =
    editReply || reply ||
    (blocked
      ? '这件物品和水果有高低差，用它换算会影响估重。'
      : assist?.needs_confirmation
        ? '您说的是图中标出的这条边吗？'
        : length
          ? '可以核对标线，也可以换个参照。'
          : assist ? '想用哪件物品作参照？' : '可以自动查找参照，也可以告诉我想用哪件物品。');
  if (photo && !edited && !redraw && !$('assistant').hidden && item?.part_kind === 'diameter' &&
      (assist?.denomination_pending || choices.length)) rimDetail(photo, item.measurement_line);
  $('referenceTools').hidden = $('assistant').hidden || !assist || !!edited || redraw;
  $('drawReference').querySelector('span').textContent = item ? '重新标线' : '在图上标线';
  $('referenceChatInput').placeholder =
    pendingLookup || (!assist?.needs_confirmation && assist?.lookup_status === 'need_model')
      ? '补充品牌、型号或其他线索'
      : plane || assist?.plane
        ? originalLength ? '补充摆放情况或更正尺寸' : '输入型号或标线长度'
        : blocked || !item
          ? '描述想用的物品或边'
          : length
            ? '继续提问或更正尺寸'
            : '回复 DeepSeek…';
  $('chatForm').hidden = !!edited && !sample;
  $('turns').hidden = !turns.length;
  if (!turns.length) $('turns').open = false;
  const log = $('turns').querySelector('ol');
  log.replaceChildren(
    ...turns.map((t) => {
      const li = el('li');
      li.append(el('p', t.message, 'shopper'));
      if (t.id !== assist.guidance?.id || t.reply !== reply || edited)
        li.append(el('p', t.reply, 'answer'));
      return li;
    })
  );
  if ($('turns').open) log.scrollTop = log.scrollHeight;
  const source = plane?.source || (originalLength && assist?.plane?.source) || assist?.component_spec || assist?.spec;
  const url = source?.source_url;
  $('spec').hidden =
    !!edited || (!plane && !length && !originalLength) || assist?.measured_length_mm != null || !/^https?:\/\//i.test(url);
  if (!$('spec').hidden) {
    $('spec').href = url;
    $('spec').textContent = source.provider === 'nominal_standard' ? '查看尺寸来源 ↗' :
      [source.name, '查看规格来源 ↗'].filter(Boolean).join(' · ');
  } else $('spec').removeAttribute('href');
  $('confirmEdge').hidden = $('assistant').hidden || !!edited || !item || !assist?.needs_confirmation || redraw;
  referenceChoices(assist, item, edited, redraw);
  const submit = $('confirmScale');
  submit.hidden = enabled && consent && !sample && !edited && !length && Boolean(assist);
  submit.textContent = sample
    ? '确认尺寸并估重'
    : !enabled
      ? '重新连接'
      : !consent
        ? '允许 DeepSeek 查看照片'
        : edited
          ? '确认新标线'
          : length
            ? '确认尺寸并估重'
            : '自动查找参照';
  $('info').textContent = sample
    ? '可拖动标线试试，练习结果会单独记录。'
    : !enabled
      ? 'DeepSeek 暂未连接，请检查服务配置。'
      : !consent
        ? '需要发送照片缩略图和参照物局部，才能继续识别。'
        : '';
  $('undoLine').hidden = !edited;
  $('scaleHint').textContent = !sample && !edited && length && latest(order)?.stage === 'first'
    ? scaleHint(item, latest(order)?.detected_instances) : '';
  $('scaleHint').hidden = !$('scaleHint').textContent;
  $('undoLine').textContent = draftLine ? (item ? '取消调整' : '取消标线') : '还原标线';
}

export function history(orders, filter, open, comparing = false) {
  screen('history');
  document
    .querySelectorAll('[data-filter]')
    .forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filter === filter)));
  const list = $('historyList');
  list.replaceChildren();
  const state = $('statusFilter').value, query = $('searchHistory').value;
  const visible = filterRecords(orders, filter, state, query);
  const entries = comparing ? visible.filter(o => o.repeat_photo) : visible;
  const filtered = filter !== 'all' || state !== 'all' || !!query.trim();
  $('recordCount').textContent = entries.length + ' 条记录';
  $('clearFilters').hidden = !filtered;
  const compare = $('compareApple');
  compare.hidden = repeatEstimate(visible).count < 3;
  compare.textContent = comparing ? '退出对比' : '同一颗苹果多次估重';
  compare.setAttribute('aria-pressed', String(comparing));
  compare.onclick = () => history(orders, filter, open, !comparing);
  const picked = new Map();
  $('repeatNote').hidden = !comparing;
  function recalculate() {
    const stats = repeatEstimate(picked.values());
    $('repeatTotal').textContent = stats.count < 3
      ? '已选 ' + stats.count + ' 张，还差 ' + (3 - stats.count) + ' 张'
      : stats.count + ' 张的中位数为 ' + number(stats.median) + ' 克。单次估重从 ' +
        number(stats.low) + ' 到 ' + number(stats.high) + ' 克。' +
        (stats.high - stats.low > stats.median * .2 ? '波动较大，建议用秤复核。' : '');
  }
  if (comparing) recalculate();
  if (!entries.length)
    list.append(el('p', filtered ? '没有符合条件的记录' : '暂无估重记录'));
  for (const o of entries) {
    const btn = el('button', null, 'record'),
      title = el('span');
    const titleText =
      o.order_id && !o.order_id.startsWith('DEMO-') && !/^\d{8}-[0-9a-z]{6}$/i.test(o.order_id)
        ? o.order_id
        : fruit(o) + '估重';
    const stateName = recordState(o);
    title.append(
      el('strong', titleText),
      el(
        'small',
        [mode(o), recordDate(o), saved(o) ? stateName : '']
          .filter(Boolean)
          .join(' · ')
      )
    );
    const thumb = el('span', null, 'thumb');
    thumb.append(icon('image'));
    if (o.has_photo ?? (o.views?.length || latest(o)?.photo_index)) {
      const img = el('img');
      img.alt = '';
      img.loading = 'lazy';
      img.onerror = () => img.replaceWith(thumb);
      img.src = imageUrl(o.id, 1);
      btn.append(img);
    } else btn.append(thumb);
    btn.dataset.status = o.status;
    btn.append(
      title,
      el('b', saved(o) && Number.isFinite(o.prediction_g) ? number(o.prediction_g) + ' 克' : stateName),
      icon('next')
    );
    if (comparing) {
      btn.lastElementChild.remove();
      btn.setAttribute('aria-pressed', 'false');
      btn.onclick = () => {
        if (picked.has(o.repeat_photo)) picked.delete(o.repeat_photo);
        else picked.set(o.repeat_photo, o);
        for (const [i, child] of Array.from(list.children).entries()) {
          const selected = picked.get(entries[i].repeat_photo)?.id === entries[i].id;
          child.setAttribute('aria-pressed', String(selected));
          child.disabled = !selected && picked.has(entries[i].repeat_photo);
        }
        recalculate();
      };
    } else if (o.status === 'stopped') {
      btn.disabled = true;
      btn.lastElementChild.remove();
    } else btn.onclick = () => open(o.id);
    list.append(btn);
  }
}

async function thumbnail(parent, order, index, name, items, ref) {
  const fig = el('figure'),
    canvas = el('canvas'),
    title = el('figcaption', name);
  canvas.setAttribute('aria-label', name);
  fig.append(title);
  parent.append(fig);
  try {
    const photo = await decode(imageUrl(order.id, index));
    if (!fig.isConnected) return;
    fig.append(canvas);
    paint(canvas, photo, { items, ref, label: lengthText(referenceLength(ref)) });
  } catch {
    title.textContent = name + ' · 暂时无法读取照片';
  }
}
export function alignment(order) {
  screen('alignment', order, 1);
  const p = order.pending_alignment;
  const host = $('alignPhotos');
  host.replaceChildren();
  thumbnail(host, order, p.base_image_index, '首图', p.base_instances);
  thumbnail(host, order, p.view_image_index, '新视角', p.view_instances);
  $('pairs').replaceChildren(
    ...p.base_instances.map((item, i) => {
      const label = el('label', '首图 ' + fruitNumber(item, i) + ' 号'),
        select = el('select');
      select.required = true;
      select.dataset.base = item.id;
      select.add(new Option('选择对应的水果', ''));
      p.view_instances.forEach((v, j) => select.add(new Option('新视角 ' + fruitNumber(v, j) + ' 号', v.id)));
      select.value = p.pairs?.find((pair) => pair.base_id === item.id)?.view_id || '';
      label.append(select);
      return label;
    })
  );
}
export function pairs() {
  const rows = Array.from($('pairs').querySelectorAll('select'), (s) => ({
    base_id: s.dataset.base,
    view_id: s.value,
  }));
  if (!rows.length || new Set(rows.map((r) => r.view_id)).size !== rows.length)
    throw new Error('同一颗水果只能对应一次。');
  return rows;
}

const disposers = new Set();
export function clearViews() {
  disposers.forEach((dispose) => dispose());
  disposers.clear();
  $('views').open = $('surfaces').open = $('turns').open = false;
  $('views').querySelector('.photos').replaceChildren();
  $('fruits').replaceChildren();
}
async function surface(host, order, payload) {
  const token = Symbol();
  host.ticket = token;
  host.viewer?.dispose();
  host.replaceChildren(el('p', '正在生成照片表面…'));
  try {
    const [data] = await Promise.all([
      api(path(order.id) + '/surface', payload),
      import('../fruit-mesh.js'),
    ]);
    if (!host.isConnected || token !== host.ticket) return;
    if (!data.available) throw new Error();
    host.replaceChildren();
    host.viewer = window.FruitMeshPreview.mountCloud(host, data, { compact: true });
  } catch {
    if (token === host.ticket) host.replaceChildren(el('p', '暂时无法显示照片表面。'));
  }
}
export function surfaceOptions(order, instances, index) {
  const panel = $('surfaces'),
    row = panel.querySelector('.actions'),
    host = panel.querySelector('.surface');
  panel.hidden = !instances.length;
  row.replaceChildren();
  host.replaceChildren();
  disposers.add(() => {
    host.ticket = null;
    host.viewer?.dispose();
  });
  instances.forEach((item, i) => {
    const b = el('button', fruitNumber(item, i) + ' 号');
    b.onclick = () => surface(host, order, { image_index: index, instance_id: item.instance_id });
    row.append(b);
  });
}

function fruitDetail(row, i, order, items) {
  const details = el('details'),
    title = el('summary');
  const label = fruitNumber(row, i) + ' 号';
  title.append(el('span', label));
  const berry = isStrawberry(order);
  if (items.length > 1) title.append(el('strong', number(row.weight_g) + ' 克'));
  else title.append(el('strong', berry ? '查看尺寸' : '查看三维形状'));
  details.append(title);
  if (berry) {
    // The two projected diameters do not define a third axis or a 3D reconstruction.
    const { major, minor } = row.dimensions_mm || {};
    const axes = [['长径', major], ['短径', minor]]
      .filter(([, size]) => Number.isFinite(size) && size > 0)
      .map(([name, size]) => name + ' ' + lengthText(size));
    details.append(el('p', axes.join(' · ') || '暂无可用尺寸'));
    if (row.shapes?.strawberry_power?.outside_training_range)
      details.append(el('p', '这颗草莓的尺寸超出样本范围。'));
    return details;
  }
  let viewer;
  details.ontoggle = async () => {
    if (!details.open || details.childElementCount > 1) return;
    const model = el('div', null, 'model'),
      facts = el('div', null, 'facts'),
      mesh = el('div');
    const d = row.dimensions_mm;
    facts.append(el('strong', label + '的三维形状'));
    const usedPair = saved(order) ? order.locked_evidence?.mass_route : order.mass_route;
    if (d) facts.append(el('p', (usedPair ? '原始轮廓推算 ' : '') +
      [d.major, d.minor, d.thickness].map(number).join(' × ') + ' mm'));
    if (usedPair?.perspective?.method === 'coin_cone_v1') {
      facts.append(el('p', '透视校正后的等效果径约 ' + lengthText(usedPair.perspective.diameter_mm)));
    }
    if (order.mode === 'real')
      facts.append(el('p', '绿色形状按轮廓和推算厚度绘制。照片表面只显示镜头能看到的一侧，旋转视角不会改变重量。'));
    if (order.mode === 'real') {
      const b = el('button', '查看照片表面'),
        host = el('div');
      b.onclick = () => surface(host, order, { image_index: 1, instance_id: row.instance_id });
      disposers.add(() => {
        host.ticket = null;
        host.viewer?.dispose();
      });
      facts.append(b, host);
    }
    model.append(mesh, facts);
    details.append(model);
    try {
      await import('../fruit-mesh.js');
      if (mesh.isConnected)
        viewer = window.FruitMeshPreview.mount(mesh, row, order.draft, order, { compact: true });
    } catch {
      mesh.textContent = '暂时无法打开三维视图。';
    }
  };
  disposers.add(() => viewer?.dispose());
  return details;
}
export function report(order, weight) {
  clearViews();
  screen('report', order, 2);
  const sample = order.mode === 'practice',
    berry = isStrawberry(order),
    items = order.draft?.instances || [];
  $('resultTitle').textContent = sample ? '练习估重' : '整单估重';
  const pair = saved(order) ? order.locked_evidence?.mass_route : order.mass_route;
  if (pair?.perspective?.method === 'coin_cone_v1' && pair.prediction_g === weight)
    $('resultTitle').textContent += ' · 已校正透视';
  const views = usedViews(order).filter(v => v.reference?.measurement_line?.length === 2);
  if (views.some(v => v.reference.plane?.confirmed))
    $('resultTitle').textContent = '整单估重 · 已按高低差换算';
  $('reportDate').textContent = [mode(order), recordDate(order)].filter(Boolean).join(' · ');
  $('reportState').textContent = saved(order) ? recordState(order) : '待保存';
  $('reportState').className = saved(order) ? 'confirmed' : 'unsaved';
  $('total').textContent = number(weight);
  $('scaleReading').textContent = $('total').textContent;
  $('resultNote').textContent = sample ? '' : measurementNotes(order, weight);
  $('resultNote').hidden = !$('resultNote').textContent;
  $('summary').textContent =
    items.length === 1
      ? fruit(order) + ' · 1 颗'
      : items.length
        ? fruit(order) + ' · ' + items.length + ' 颗，平均每颗 ' + number(weight / items.length) + ' 克'
        : fruit(order);
  if (berry) {
    const range = order.draft?.range_g;
    if (Array.isArray(range) && range.length === 2 && range.every(Number.isFinite) &&
        range[0] >= 0 && range[0] < weight && weight < range[1])
      $('summary').textContent += '。整单粗估范围 ' + number(range[0]) + ' 至 ' + number(range[1]) + ' 克';
    if (order.draft?.outside_training_range)
      $('summary').textContent += '。有草莓的尺寸超出样本范围，建议用秤复核。';
  }
  const price =
    order.settlement?.amount ??
    (order.unit_price_per_kg ? (order.unit_price_per_kg * weight) / 1000 : null);
  $('price').textContent = price == null ? '' : '预计金额 ¥' + price.toFixed(2);
  $('closeOrder').hidden = saved(order);
  $('saved').hidden = !saved(order);
  const weighed = order.status === 'verified' && !sample && Number.isFinite(order.truth_g);
  $('verifyWeight').hidden = sample || !saved(order);
  $('verifyWeight').textContent = weighed ? '更正实称' : '录入实称';
  $('weighed').hidden = !weighed;
  $('truth').textContent = weighed ? number(order.truth_g) : '';
  const difference = weighed ? Math.round(weight * 100) - Math.round(order.truth_g * 100) : 0;
  $('delta').textContent = !weighed ? '' : difference === 0 ? '与实称一致'
    : (difference > 0 ? '估高 ' : '估低 ') + number(Math.abs(difference) / 100) + ' 克';
  const canAdd = !sample && !saved(order) && !berry;
  $('side').hidden = !canAdd || !!order.followups_used || order.views?.some((v) => v.stage === 'side');
  $('oblique').hidden = !canAdd || order.views?.some((v) => v.stage === 'oblique');
  $('angles').hidden = $('side').hidden && $('oblique').hidden;
  $('fruits').replaceChildren(...items.map((row, i) => fruitDetail(row, i, order, items)));
  $('views').hidden = !views.length;
  $('details').hidden = !items.length && !views.length;
  $('views').ontoggle = () => {
    const host = $('views').querySelector('.photos');
    if (!$('views').open || host.children.length) return;
    for (const v of views)
      thumbnail(
        host,
        order,
        v.image_index,
        [stageName[v.stage], v.reference.label, v.reference.plane?.confirmed
          ? '换算后约 ' + lengthText(v.reference.length_mm) : ''].filter(Boolean).join(' · '),
        [],
        v.reference
      );
  };
}
