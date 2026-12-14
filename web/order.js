import { api, createWriter, path, uid, imageUrl } from './ui/api.js';
import {
  latest,
  saved,
  currentCapture,
  guidance,
  lineSubmission,
  referenceRequest,
  estimateFromTurn,
  result,
  closeRequest,
  lengthText,
  imageIndex,
  fruit,
  fruitNumber,
  number,
  referenceLength,
  firstReference,
  verificationRequest,
} from './ui/domain.js';
import { paint, bindCamera, decode, raster, lineEditor } from './ui/photo.js';
import { linePicker } from './ui/line-picker.js';
import { placeGrip, touchLens, followKeyboard } from './ui/touch.js';
import { createNavigation } from './ui/navigation.js';
import { mountFruitPicker } from './ui/fruit-picker.js';
import { card, practiceFruit, practiceCapture } from './ui/practice.js';
import { mountIcons } from './ui/icons.js';
import { initVoice, stopVoice, normalizeLengths } from './ui/voice.js';
import { settings } from './ui/settings.js';
import {
  $,
  screen,
  working,
  showReference,
  history,
  alignment,
  pairs,
  report,
  clearViews,
  surfaceOptions,
} from './ui/views.js';

mountIcons();
initVoice();
const writer = createWriter(),
  options = settings(),
  canvas = $('markCanvas');
let config,
  order,
  photo,
  edited,
  expanded = false,
  busy = false,
  filter = 'all',
  entries = [];
let boundCapture = null;
let actionForRetry,
  picker,
  annotation = {},
  referenceKey,
  restoredRevision,
  confirmAction;
const view = () => document.body.dataset.screen;
const navigation = createNavigation({
  blocked: () => busy || writer.pending,
  reopen: () => run(openWorkspace),
});
const sample = () => order?.mode === 'practice';
const atTop = () => window.scrollTo({ top: 0, behavior: 'instant' });

function notice(message = '', retry) {
  $('notice').hidden = !message;
  $('notice').querySelector('span').textContent = message;
  $('retry').hidden = !retry;
  actionForRetry = retry;
}
async function refreshConfig() {
  config = await api('/api/config');
  options.sync(config);
}
async function run(task) {
  if (busy) return;
  if (writer.pending && task !== actionForRetry) {
    $('notice').scrollIntoView({ block: 'center' });
    return;
  }
  stopVoice();
  busy = true;
  notice();
  const previous = document.activeElement,
    old = view();
  if (old === 'history') navigation.remember({
    filter, query: $('searchHistory').value, status: $('statusFilter').value,
  });
  const sections = document.querySelectorAll(
    'header,#start,#measure,#details,#history,#alignment,#orderExtras,#notice'
  );
  sections.forEach((node) => (node.inert = true));
  let failedToOpen = false;
  try {
    await task();
  } catch (error) {
    failedToOpen = task === openWorkspace;
    if (failedToOpen && order) {
      reset();
      screen('start');
    }
    if (error.duplicateView && order?.status === 'awaiting_choice') {

      await loadPhoto(1);
      await present(order, { restoring: true });
      notice(error.message);
      $('notice').scrollIntoView({ block: 'nearest' });
      return;
    }
    if (view() === 'working') {
      if (boundCapture && boundCapture === currentCapture(order, config)?.capture_token) reference();
      else if (order)
        unavailable(
          order.status === 'awaiting_choice' ? '估重还未完成' : '暂时无法识别',
          '请重试本次操作。',
          false,
          false
        );
      else screen('start');
    }
    let retry = null;
    if (writer.pending) retry = () => writer.retry();
    else if (failedToOpen || task === showHistory) retry = task;
    else if (order && (error.status === 409 || view() === 'retake')) retry = () => resume(order.id);
    else if (!config) retry = refreshConfig;
    notice(error.message || '操作未完成，请重试。', retry);
    $('notice').scrollIntoView({ block: 'nearest' });
  } finally {
    busy = false;
    sections.forEach((node) => (node.inert = writer.pending && node.id !== 'notice'));
    const locationKey = view() === 'history' ? '#history'
      : order?.id && ['reference', 'pickFruit', 'report', 'alignment', 'retake'].includes(view())
        ? (['reference', 'pickFruit'].includes(view()) ? '#reference/' : '#order/') + order.id : '';
    if (!failedToOpen && !writer.pending) navigation.sync(locationKey);
    if (writer.pending) $('retry').focus();
    else if (previous === $('retry') && $('retry').hidden && old === view()) {
      document.querySelector('main section:not([hidden]) button.primary:not([hidden])')?.focus();
    } else if (old !== view() && previous !== document.body) {
      const heading = document.querySelector('main section:not([hidden]) h1:not([hidden])');
      const target =
        Array.from(document.querySelectorAll('main h1')).find((h) => h.getClientRects().length) || heading;
      if (target) {
        target.tabIndex = -1;
        target.focus({ preventScroll: true });
      }
    } else if (previous?.getClientRects().length) previous.focus({ preventScroll: true });
  }
}
function post(suffix, body, next = present) {
  return writer.post(path(order.id) + '/' + suffix, body, next);
}
function draw() {
  const original = $('viewOriginal').ariaPressed === 'true';
  const visible = photo && !$('measure').hidden;
  if (visible) paint(canvas, photo, original ? {} : annotation);
  const line = visible && !original && view() === 'reference' && !$('drawReference').disabled
    ? annotation.line || annotation.ref?.measurement_line : null;
  placeGrip($('lineGrip'), canvas, line);
}
function mark(data = {}, tag = '实拍照片', editable = false) {
  annotation = data;
  canvas.classList.toggle('inspect-fruit', !!data.targets?.length);
  canvas.title = data.targets?.length ? '点选水果查看单颗重量' : '';
  $('photoTag').textContent = tag;
  $('photoTag').hidden = !tag;
  $('viewOriginal').hidden = !data.ref && !data.line && !data.items?.length && !data.preview && !data.contours?.length;
  $('viewOriginal').ariaPressed = 'false';
  $('photoHost').classList.toggle('editing', editable);
  $('photoHost').style.setProperty('--ratio', photo ? photo.width / photo.height : 1.78);
  $('photoHost').classList.toggle('portrait', !!photo && photo.width < photo.height);
  canvas.hidden = !photo;
  if (!photo) {
    canvas.width = 1;
    canvas.height = 1;
  }
  draw();
}
function reset() {
  clearViews();
  picker = null;
  order = photo = edited = referenceKey = confirmAction = null;
  boundCapture = null;
  annotation = {};
  expanded = false;
  $('referenceChatInput').value = '';
  $('turns').querySelector('ol').replaceChildren();
  $('historyList').replaceChildren();
  entries = [];
  canvas.width = canvas.height = 1;
}
function home() {
  reset();
  options.reset();
  clearFilters();
  screen('start');
  atTop();
}
function unavailable(title, text, retry = true, showDetections = true) {
  screen('retake', order);
  $('retake').querySelector('h1').textContent = title;
  $('retake').querySelector('p').textContent = text;
  $('retryPhoto').hidden = !retry || !photo;
  const obs = showDetections ? latest(order) : null;
  mark({ items: obs?.detected_instances }, sample() ? '练习' : '实拍照片');
  if (order.status === 'awaiting_choice' || (order.status === 'need_reference' && !boundCapture))
    $('morePhoto').hidden = true;
  if (obs?.detected_instances?.length) surfaceOptions(order, obs.detected_instances, imageIndex(order));
}
function displayGuide() {
  if (sample()) return { item: card, length: card.length_mm };
  if (!boundCapture || boundCapture !== currentCapture(order, config)?.capture_token)
    throw new Error('照片已更新，请刷新记录。');
  return guidance(order, config);
}
function reference() {
  const data = displayGuide(),
    { assist, item, length, draftLine } = data;
  const key = [
    order.id,
    latest(order)?.capture_token,
    assist?.selection_revision || assist?.guidance?.id,
  ].join('/');
  if (key !== referenceKey) {

    edited = draftLine || null;
    restoredRevision = null;
    referenceKey = key;
  }
  const cloud = config.reference_assist_cloud,
    consent = options.state.consent;
  showReference(order, data, edited, cloud, consent, photo);
  updateConfirmation();
  const items = sample() ? practiceFruit() : latest(order)?.detected_instances || [];
  const countLabel = latest(order)?.fruit_selection_required === false ? '已选择 ' : '已识别 ';
  const contours = cloud && consent && !edited && assist?.scene_choices?.length > (item ? 1 : 0)
    ? assist.scene_choices : [];
  mark(
    {
      ref: edited && draftLine ? null : item,
      contours,
      items,
      line: edited,
      label:
        edited && !sample() ? '' : lengthText(data.originalLength || length),
      preview: !edited && !draftLine && assist?.guidance?.preview_region,
      blocked: !edited && assist?.placement === 'different_surface',
    },
    sample() ? '示例练习' : items.length ? countLabel + items.length + ' 颗' : '参照标注',
    !!edited || !!item || !!contours.length
  );
  confirmAction = async () => {
    if (sample()) {
      const body = practiceCapture(order, photo, edited || card.measurement_line);
      working(order, '正在估重', 2);
      return post('capture', body);
    }
    if (!cloud) {
      await refreshConfig();
      return inspect();
    }
    if (!consent) {
      options.allow();
      return inspect();
    }
    if (edited) {
      const correction = lineSubmission(edited, draftLine);
      if (correction) return assistAction('guided-confirm', correction);
      return;
    }
    if (!length) return assistAction('guided', { message: '' });
    const payload = referenceRequest(order, config, restoredRevision);
    working(order, '正在估重', 2);
    return post('reference', payload);
  };
}
async function assistAction(mode, extra = {}) {
  const obs = currentCapture(order, config),
    { assist } = guidance(order, config);
  if (
    !obs ||
    obs.capture_token !== boundCapture ||
    !options.state.consent ||
    !config.reference_assist_cloud
  )
    throw new Error('请重新核对当前照片。');
  const payload = {
    mode,
    ...extra,
    capture_token: obs.capture_token,
    selection_revision: assist?.selection_revision || assist?.guidance?.id,
    cloud_consent: true,
  };
  const inline = view() === 'reference' && !$('assistant').hidden;
  if (inline) {
    $('assistant').setAttribute('aria-busy', 'true');
    const confirming = ['guided-choice', 'guided-plane', 'guided-standard', 'guided-coin'].includes(mode);
    $('info').textContent = extra.clicked_id ? '' : confirming ? '正在确认…' : 'DeepSeek 正在核对…';
  } else working(order, '正在核对参照', 1);
  try {
    await post('reference-assist', payload, async (updated) => {
      order = updated;
      if (currentCapture(updated, config)?.capture_token !== payload.capture_token)
        throw new Error('照片已更新，请刷新记录。');
      edited = null;
      if (extra.message) $('referenceChatInput').value = '';
      const selected = guidance(updated, config).assist;
      const manualCoin = mode === 'guided-coin' && selected?.source === 'manual_coin' &&
        selected.placement === 'same_surface' && selected.selection_revision !== payload.selection_revision;
      if (manualCoin || (mode === 'guided' && estimateFromTurn(updated, config, extra.message))) {
        const body = referenceRequest(updated, config);
        working(updated, '正在估重', 2);
        return post('reference', body);
      }
      reference();
      if (edited) canvas.scrollIntoView({ block: 'nearest', behavior: 'instant' });
      else if (!inline) $('measure').scrollIntoView({ block: 'start', behavior: 'instant' });
      else if (!$('confirmScale').hidden || !$('confirmPlane').hidden)
        ($('confirmScale').hidden ? $('confirmPlane') : $('confirmScale')).scrollIntoView({
          block: 'nearest',
          behavior: 'instant',
        });
      else $('reply').scrollIntoView({ block: 'nearest', behavior: 'instant' });
    });
  } finally {
    if (inline) {
      $('assistant').removeAttribute('aria-busy');
      $('info').textContent = '';
    }
  }
}
function pickFruit(obs) {
  if (!obs.detected_instances?.length)
    return unavailable('没有可选的水果', '请让水果完整入镜后重拍。');
  screen('pickFruit', order);
  let previous;
  try {
    previous = JSON.parse(sessionStorage.getItem('fruit-picker'));
  } catch {}
  picker = mountFruitPicker(obs, order.species, ({ items, selected, snapshot }) => {
    try {
      sessionStorage.setItem('fruit-picker', JSON.stringify(snapshot()));
    } catch {}
    mark({ items, picked: selected }, '已识别 ' + items.length + ' 颗');
  }, previous);
}
async function inspect(restoring = false) {
  if (!photo) return unavailable('这张照片无法读取', '请重新拍摄或上传照片。', false);
  if (!currentCapture(order, config)) {
    if (order.reference_policy !== 'deepseek' || latest(order)?.stage !== 'first') {
      unavailable('请重新拍摄', '这条记录的参照已失效，请开始新测量。', false);
      $('morePhoto').hidden = true;
      return;
    }

    if (!restoring) return capture('first');
    return unavailable('需要重新识别', '可直接使用原照片。', true, false);
  }
  boundCapture = currentCapture(order, config).capture_token;
  if (latest(order).fruit_selection_required) return pickFruit(latest(order));
  picker = null;
  if (!restoring && !guidance(order, config).assist && config.reference_assist_cloud && options.state.consent)
    return assistAction('guided', { message: '' });
  reference();
}
async function capture(stage) {
  boundCapture = null;
  picker = null;
  clearViews();
  edited = referenceKey = null;
  $('referenceChatInput').value = '';
  working(order, '正在识别水果');
  mark({}, '');
  atTop();
  const payload = {
    stage,
    analysis: 'auto',
    multi_view: true,
    suggest_references: true,
    expanded_recognition: stage === 'first' && order.species === 'auto' && expanded,
    cloud_scene_vision: stage === 'first' && !$('sceneOption').hidden && options.state.scene,
    image_data: photo.toDataURL('image/jpeg', 0.88),
  };
  return post('capture', payload, async (updated) => {
    order = updated;
    if (updated.status === 'need_reference' && !currentCapture(updated, config)) {
      await refreshConfig();
      if (!currentCapture(updated, config)) throw new Error('识别信息已变化，请刷新记录后重试。');
    }
    return present(updated);
  });
}
async function start(source, stage = 'first') {
  if (!config) await refreshConfig();
  const frame = source instanceof Blob ? await decode(source) : source;
  if (view() === 'start') {
    const sampleMode = !source;
    const { name, price, species, density } = options.state;
    const now = new Date(),
      pad = (n) => String(n).padStart(2, '0');
    const autoId =
      '' +
      now.getFullYear() +
      pad(now.getMonth() + 1) +
      pad(now.getDate()) +
      '-' +
      uid().slice(0, 6).toUpperCase();
    const data = {
      order_id: sampleMode ? 'DEMO-' + autoId : name || autoId,
      primary_shape: 'smart',
      ...(sampleMode
        ? { mode: 'practice', species: 'orange' }
        : {
            mode: 'real',
            species,
            reference_policy: 'deepseek',
            unit_price_per_kg: price ? Number(price) : null,
            ...(density && species !== 'strawberry' ? { density_reference_id: density } : {}),
          }),
    };
    if (sampleMode) await $('examplePhoto').decode();
    reset();
    expanded = options.state.expanded;
    photo = sampleMode ? raster($('examplePhoto')) : frame;
    working(null, '准备照片', 0);
    mark({}, '');
    return writer.post('/api/orders', data, (updated) => {
      order = updated;
      atTop();
      if (sampleMode) return reference();
      return capture('first');
    });
  }
  if (!order || sample() || !frame) return;
  photo = frame;
  return capture(stage);
}
async function loadPhoto(index) {
  try {
    photo = await decode(imageUrl(order.id, index));
  } catch {
    photo = null;
  }
}
async function present(updated, { routed = false, restoring = false } = {}) {
  if (!updated?.id) throw new Error('未读取到记录，请刷新。');
  order = updated;
  edited = null;
  atTop();
  const obs = latest(order);
  if (order.status === 'need_reference') return inspect(restoring);
  if (order.status === 'need_alignment') return alignment(order);
  if (order.status === 'stopped') return showHistory();
  if (saved(order) || order.status === 'awaiting_choice') {
    const decision = result(order, config);
    if (decision.route && !routed) {
      if (restoring) {
        unavailable('继续这次估重', '照片和参照已保留。', false);
        $('continueEstimate').hidden = false;
        return;
      }
      working(order, '正在估重', 2);
      return post('mass-route', {}, (o) => present(o, { routed: true }));
    }
    if (decision.blocked || !(decision.weight > 0)) {
      unavailable('这次没能得到可靠重量', '请换个角度重新拍摄。', false);
      $('morePhoto').hidden = true;
      return;
    }
    if (!restoring && (!photo || obs?.stage === 'side' || obs?.stage === 'oblique')) await loadPhoto(1);
    if (saved(order) && $('statusFilter').value === 'pending') $('statusFilter').value = 'all';
    report(order, decision.weight);
    const ref = firstReference(order);
    const items = order.draft?.instances || [];
    const targets = items.length > 1 ? items.flatMap((item, i) =>
      item.mask?.length >= 3 && Number.isFinite(item.weight_g)
        ? [{ id: String(i), polygon: item.mask }] : []) : [];
    mark(
      {
        items, targets,
        ref,
        label: lengthText(referenceLength(ref)),
      },
      sample() ? '示例练习' : fruit(order)
    );
    for (const { id } of targets) {
      const row = $('fruits').children[Number(id)];
      row.addEventListener('toggle', () => {
        if (annotation.targets !== targets || view() !== 'report' || $('viewOriginal').ariaPressed === 'true') return;
        if (!row.open && annotation.focus !== Number(id)) return;
        focusFruit(row.open ? Number(id) : null);
        draw();
      });
    }
    return;
  }
  if (
    sample() &&
    order.status === 'open' &&
    order.species === 'orange' &&
    order.order_id?.startsWith('DEMO-')
  ) {
    await $('examplePhoto').decode();
    photo = raster($('examplePhoto'));
    return reference();
  }
  if (sample()) return unavailable('练习尚未完成', '从首页可以重新开始练习。', false);
  const hint = {
    mixed_fruit: '这张照片没能分清每颗水果，请留出间隙再拍一次。',
    recognition_only: obs?.detected_instances?.length && obs.detected_instances.every((item) => item.truncated)
      ? '水果没有拍全，请把镜头拉远一点，让整颗水果都在画面里。'
      : '请选用支持估重的水果，拍清整颗果实。',
    no_instances: '请让水果完整入镜，避免重叠和反光。',
    models_missing: '识别服务暂不可用，请稍后重试。',
    expanded_models_missing: order.species === 'strawberry' ? '草莓识别暂不可用。' : '更多水果的识别服务暂不可用。',
  };
  unavailable(
    order.status === 'open' ? '添加照片' : '请换一张照片',
    hint[obs?.vision_status] || '请把水果和参照物一起拍清楚。'
  );
}
async function resume(id) {
  const data = await api(path(id));
  reset();
  order = data;
  if (data.status !== 'open') await loadPhoto(data.status === 'need_reference' ? imageIndex(data) : 1);
  await present(data, { restoring: true });
}
async function showHistory() {
  const data = await api('/api/orders/summary').catch((e) => {
    if (e.status === 404) return api('/api/orders');
    throw e;
  });
  const filters = navigation.filters;
  if (filters) {
    filter = filters.filter;
    $('searchHistory').value = filters.query;
    $('statusFilter').value = filters.status === 'pending' && saved(order) ? 'all' : filters.status;
  }
  reset();
  entries = (data.orders || data).slice().sort((a, b) => String(b.created_at).localeCompare(a.created_at));
  renderList();
  atTop();
}
function renderList() {
  history(entries, filter, (id) => run(() => resume(id)));
}
function clearFilters() {
  filter = 'all';
  $('searchHistory').value = '';
  $('statusFilter').value = 'all';
}
$('searchHistory').oninput = renderList;
$('statusFilter').onchange = renderList;
$('clearFilters').onclick = () => {
  clearFilters();
  renderList();
  $('searchHistory').focus();
};

function click(id, task) {
  $(id).onclick = () => run(task);
}
click('navSetup', home);
click('nextOrder', home);
click('navHistory', showHistory);
click('refresh', showHistory);
document.querySelector('.skip-link').onclick = event => {
  event.preventDefault();
  $('workspace').focus();
};
$('brand').onclick = (e) => {
  e.preventDefault();
  if (!busy) run(home);
};
$('retry').onclick = () => run(actionForRetry);
const guidePages = [...document.querySelectorAll('#help .guide-steps button')];
function showGuidePage(active) {
  guidePages.forEach((button, i) => {
    const art = $(button.getAttribute('aria-controls'));
    button.setAttribute('aria-pressed', String(active === i));
    art.hidden = active !== i;
    if (active === i) $('zoomGuide').href = art.href;
  });
  $('nextGuide').textContent = active ? '知道了' : '下一张';
  $('guideMore').open = false;
  $('help').scrollTop = 0;
}
guidePages.forEach((button, i) => (button.onclick = () => showGuidePage(i)));
$('nextGuide').onclick = () => {
  if ($('helpSelect').hidden) $('help').close();
  else showGuidePage(1);
};
$('guide').onclick = () => {
  showGuidePage(document.body.dataset.screen === 'reference' ? 1 : 0);
  $('help').showModal();
};
document.querySelectorAll('[data-dismiss]').forEach((b) => (b.onclick = () => b.closest('dialog').close()));
document.querySelectorAll('[data-filter]').forEach(
  (b) =>
    (b.onclick = () => {
      filter = b.dataset.filter;
      renderList();
    })
);
if (/Mac|iPhone|iPad/.test(navigator.platform)) $('modifier').textContent = '⌘';
$('toggleMarks').onclick = () => {
  $('marks').hidden = !$('marks').hidden;
  $('toggleMarks').ariaPressed = String(!$('marks').hidden);
};
$('viewOriginal').onclick = () => {
  $('viewOriginal').ariaPressed = String($('viewOriginal').ariaPressed !== 'true');
  if (view() === 'report') focusFruit(null);
  draw();
};
function focusFruit(index) {
  const item = annotation.items?.[index];
  annotation.focus = index;
  $('photoTag').textContent = item
    ? fruitNumber(item, index) + ' 号 · ' + number(item.weight_g) + ' 克'
    : sample() ? '示例练习' : fruit(order);
  for (const [i, row] of [...$('fruits').children].entries())
    row.classList.toggle('highlighted', i === index);
}
new ResizeObserver(draw).observe(canvas);
lineEditor(
  canvas,
  () => {
    if (view() === 'pickFruit' && picker && !busy && !writer.pending && $('viewOriginal').ariaPressed !== 'true')
      return { key: boundCapture, contours: picker.items };
    if (view() === 'report' && annotation.targets?.length && !busy && !writer.pending &&
        $('viewOriginal').ariaPressed !== 'true')
      return { key: 'report/' + order.id, contours: annotation.targets };
    if (
      busy ||
      writer.pending ||
      view() !== 'reference' ||
      $('drawReference').disabled ||
      (!annotation.ref && !edited && !annotation.contours?.length) ||
      $('viewOriginal').ariaPressed === 'true'
    )
      return null;
    return {
      key: referenceKey,
      ref: annotation.ref,
      line: edited || annotation.ref?.measurement_line,
      contours: annotation.contours,
      edited,
    };
  },
  (line, moving) => {
    stopVoice();
    edited = line;
    annotation.line = line;
    if (!sample()) annotation.label = '';
    if (moving) draw();
    else reference();
  },
  (id) => {
    if (view() === 'pickFruit') return picker?.toggle(id);
    if (view() !== 'report') return chooseContour(id);
    focusFruit(annotation.focus === Number(id) ? null : Number(id));
    draw();
  },
  touchLens(canvas, () => photo)
);
$('lineGrip').onpointerdown = event => canvas.onpointerdown(event);
function chooseContour(id) {
  if (busy || edited || !id || sample() || view() !== 'reference' || annotation.ref?.id === id) return;
  const candidate = annotation.contours?.find((item) => item.id === id);
  if (!candidate) return;
  if ($('referenceChatInput').value.trim()) {
    $('voiceStatus').textContent = '请先发送或清空输入内容。';
    return;
  }
  run(async () => {

    mark({ items: annotation.items, ref: candidate, contours: annotation.contours }, candidate.label, true);
    $('measurement').hidden = true;
    for (const element of ['spec', 'standardChoices', 'quickReplies', 'edgeChoices', 'planeReview',
      'confirmPlane', 'confirmScale']) $(element).hidden = true;
    for (const button of $('sceneChoices').querySelectorAll('button')) {
      button.setAttribute('aria-pressed', String(button.dataset.referenceId === id));
      button.disabled = true;
    }
    $('reply').textContent = '正在核对' + candidate.label + '…';
    try {
      await assistAction('guided', { clicked_id: id, message: '' });
    } catch (error) {
      if (view() === 'reference') reference();
      throw error;
    }
  });
}
$('sceneChoices').onclick = (event) => chooseContour(event.target.closest('button')?.dataset.referenceId);
$('quickReplies').onclick = (event) => {
  const message = event.target.closest('button')?.dataset.reply;
  if (message && !$('referenceChatInput').value.trim()) run(() => assistAction('guided', { message }));
};
click('undoLine', () => {
  restoredRevision = displayGuide().assist?.selection_revision;
  edited = null;
  reference();
});
click('confirmFruit', async () => {
  if (view() !== 'pickFruit' || !picker) return;
  const body = picker.request(currentCapture(order, config));
  const button = $('confirmFruit'), label = button.textContent;
  button.textContent = '正在确认…';
  try {
    return await post('select-fruit', body, updated => {
      try { sessionStorage.removeItem('fruit-picker'); } catch {}
      return present(updated);
    });
  } finally {
    if (view() === 'pickFruit') button.textContent = label;
  }
});
click('confirmScale', () => confirmAction());
click('confirmEdge', () => assistAction('guided-choice'));
click('confirmPlane', () => assistAction('guided-plane'));
$('standardChoices').onclick = (event) => {
  const code = event.target.closest('button')?.dataset.code;
  if (code) run(() => assistAction('guided-standard', { standard_code: code }));
};
$('turns').ontoggle = () => {
  const log = $('turns').querySelector('ol');
  if ($('turns').open) log.scrollTop = log.scrollHeight;
};
const pickLine = linePicker();
$('drawReference').onclick = () => {
  if (busy || writer.pending || !photo || sample() || view() !== 'reference') return;
  const key = referenceKey;
  pickLine(photo, (line, code) =>
    run(() => {
      if (key !== referenceKey || view() !== 'reference') throw new Error('照片已更新，请重新标线。');
      if (code) return assistAction('guided-coin', { draw_new: true, line, standard_code: code, same_plane: true });
      return assistAction('guided-confirm', { draw_new: true, line });
    }), config.manual_coins
  );
};
click('findAnother', () => assistAction('guided', { find_another: true, message: '' }));
function updateConfirmation() {
  const field = $('referenceChatInput');
  field.style.height = 'auto';
  if (field.value) field.style.height = (field.scrollHeight + 2) + 'px';
  const pending = !$('assistant').hidden && !$('chatForm').hidden && !!field.value.trim();
  for (const button of document.querySelectorAll('#standardChoices button, #quickReplies button, #sceneChoices button'))
    button.disabled = pending || button.getAttribute('aria-pressed') === 'true';
  for (const id of ['confirmEdge', 'confirmPlane', 'confirmScale', 'findAnother', 'drawReference']) {
    $(id).disabled = pending;
    $(id).title = pending ? '请先发送或清空输入内容' : '';
  }
  if (!pending && edited && !sample() && config?.reference_assist_cloud && options.state.consent &&
      !lineSubmission(edited, displayGuide().draftLine)) {
    $('confirmScale').disabled = true;
    $('confirmScale').title = '请先调整标线两端';
  }
  $('referenceChatSend').disabled = !field.value.trim();
  if (pending) $('lineGrip').hidden = true;
  else if (view() === 'reference' && $('lineGrip').hidden) draw();
}
followKeyboard($('referenceChatInput'));
$('referenceChatInput').oninput = updateConfirmation;
$('referenceChatInput').onkeydown = (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    $('chatForm').requestSubmit();
  }
};
$('chatForm').onsubmit = (e) => {
  e.preventDefault();
  const message = normalizeLengths($('referenceChatInput').value.trim().replace(/[\r\n\t]+/g, '，'));
  if (message) {
    if (matchMedia('(pointer: coarse)').matches) $('referenceChatInput').blur();
    run(() => assistAction('guided', { message }));
  }
};
const camera = bindCamera({
  accept: (file, stage) => run(() => start(file, stage)),
  report: notice,
  canDrop: () => !busy && !writer.pending && view() === 'start',
});
for (const id of ['takePhoto', 'restartCamera']) $(id).onclick = () => camera.shoot('first');
for (const id of ['choosePhoto', 'replace']) $(id).onclick = () => camera.upload('first');
click('openPractice', () => start(null));
click('retryPhoto', () => capture('first'));
click('continueEstimate', () => present(order));
click('reloadOrder', () => resume(order.id));
click('stop', () => {
  if (confirm('结束这次估重？记录和照片会保留。')) return post('stop', {});
});
click('closeOrder', () => post('close', {
  ...closeRequest(order, config),
  expected_prediction_g: Number(result(order, config).weight.toFixed(2)),
  expected_updated_at: order.updated_at,
}));
click('keepFirst', () => post('close', {
  currency: 'CNY',
  expect_side_capture_token: latest(order).capture_token,
  expected_updated_at: order.updated_at,
  mass_route_token: order.mass_route?.status === 'estimated' ? order.mass_route.token : undefined,
}));

const weighForm = $('verifyForm');
function readWeights() {
  return [$('grossWeight').valueAsNumber, $('tareWeight').value === '' ? 0 : $('tareWeight').valueAsNumber];
}
weighForm.oninput = () => {
  const [gross, tare] = readWeights();
  const net = gross - tare;
  const validInputs = $('grossWeight').validity.valid && $('tareWeight').validity.valid;
  $('netPreview').textContent = !Number.isFinite(net) ? ''
    : !validInputs ? '请输入 0 至 100000 克的重量，最多保留两位小数。'
    : net > 0 ? '实称净重 ' + number(net) + ' 克' : '秤读数应大于容器重量。';
  $('saveVerification').disabled = !(net > 0) || !weighForm.checkValidity() ||
    (order.status === 'verified' && $('verifyReason').value.trim().length < 2);
};
$('verifyWeight').onclick = () => {
  if (busy || writer.pending || !saved(order) || sample()) return;
  stopVoice();
  const editing = order.status === 'verified';
  weighForm.reset();
  $('verifyTitle').textContent = editing ? '更正实称' : '录入实称';
  $('verifySubject').textContent = fruit(order) + ' · 原估重 ' + number(order.prediction_g) + ' 克';
  $('reasonField').hidden = !editing;
  $('verifyReason').required = editing;
  if (editing) {
    $('grossWeight').value = order.gross_g ?? '';
    $('tareWeight').value = order.tare_g || '';
  }
  weighForm.oninput();
  $('verification').showModal();
};
weighForm.onsubmit = e => {
  e.preventDefault();
  if (busy || writer.pending || !$('verification').open) return;
  let body;
  try {
    body = verificationRequest(order, ...readWeights(), $('verifyReason').value);
  } catch (err) {
    $('netPreview').textContent = err.message;
    return;
  }
  $('verification').close();
  run(() => post(order.status === 'verified' ? 'amend-verify' : 'verify', body));
};
for (const viewName of ['side', 'oblique'])
  $(viewName).onclick = () => {
    $('extraTitle').textContent = viewName === 'side' ? '从侧面补拍' : '从斜上方补拍';
    $('extraCamera').onclick = () => {
      $('extra').close();
      camera.shoot(viewName);
    };
    $('extraUpload').onclick = () => {
      $('extra').close();
      camera.upload(viewName);
    };
    $('extra').showModal();
  };
function align(keep) {
  const body = {
    capture_token: order.pending_alignment.capture_token,
    ...(keep ? { use_previous: true } : { pairs: pairs() }),
  };
  return post('alignment', body);
}
$('alignmentForm').onsubmit = (e) => {
  e.preventDefault();
  run(() => align(false));
};
click('skip', () => align(true));

async function openWorkspace() {
  const hash = navigation.hash;
  await refreshConfig();
  if (hash === '#history') return showHistory();
  const id = /^#(?:reference|order)\/([a-f0-9]{32})$/.exec(hash)?.[1];
  if (id) await resume(id);
  else if (view() !== 'start') home();
}
run(openWorkspace);
