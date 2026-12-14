import { fruitNumber, species } from './domain.js';
import { icon } from './icons.js';

const supported = new Set(['apple', 'orange', 'strawberry']);
const nameOf = (key) => species[key] || '其他水果';

function exclusion(item) {
  if (item.truncated === true) return '未拍全';
  if (item.quality_ok === false) return '不清晰';
  if (!supported.has(item.label) || !item.id) return '暂不支持';
  return '';
}

function contour({ mask, box }) {
  if (mask?.length >= 3) return mask;
  if (box?.length !== 4) return [];
  const [x1, y1, x2, y2] = box;
  return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
}

// Keep the original image order and IDs. Only the selection is mutable.
export function fruitSelection(obs, preferred, previous) {
  const items = obs.detected_instances.map((raw, index) => {
    const item = { ...raw, id: raw.instance_id || raw.id, number: fruitNumber(raw, index), polygon: contour(raw) };
    item.disabledReason = exclusion(item);
    return item;
  });
  const groups = [...new Set(items.map((item) => item.label))].map((label) => {
    const members = items.filter((item) => item.label === label);
    return { label, members, eligible: members.filter((item) => !item.disabledReason) };
  });
  let active = groups.find((g) => g.label === preferred && g.eligible.length) ||
    groups.reduce((a, b) => b.eligible.length > a.eligible.length ? b : a);
  const selected = new Set(active.eligible.map((item) => item.id));
  // Each type keeps its own subset, but a submission always has exactly one type.
  const subsets = new Map();
  if (obs.capture_token && previous?.token === obs.capture_token) {
    const choices = Array.isArray(previous.groups) ? previous.groups : [previous];
    for (const group of groups) {
      const ids = choices.find(c => c?.label === group.label)?.ids;
      if (!group.eligible.length || !Array.isArray(ids) || ids.length > group.eligible.length ||
          new Set(ids).size !== ids.length || !ids.every(id => group.eligible.some(item => item.id === id))) continue;
      subsets.set(group.label, ids.slice());
      if (previous.label === group.label) {
        active = group;
        selected.clear();
        for (const id of ids) selected.add(id);
      }
    }
  }
  function snapshot() {
    subsets.set(active.label, [...selected]);
    return {
      token: obs.capture_token, label: active.label,
      groups: Array.from(subsets, ([label, ids]) => ({ label, ids: ids.slice() })),
    };
  }
  function selectAll() {
    for (const item of active.eligible) selected.add(item.id);
  }
  function switchGroup(label) {
    const group = groups.find((g) => g.label === label);
    if (!group?.eligible.length || active === group) return;
    subsets.set(active.label, [...selected]);
    selected.clear();
    active = group;
    if (subsets.has(label)) {
      for (const id of subsets.get(label)) selected.add(id);
    } else selectAll();
  }
  function toggle(id) {
    const item = items.find((entry) => entry.id === id);
    if (!item || item.disabledReason) return;
    // A direct tap selects just that fruit. Tabs restore each earlier selection.
    if (item.label !== active.label) {
      subsets.set(active.label, [...selected]);
      selected.clear();
      active = groups.find((g) => g.label === item.label);
    }
    if (selected.has(id)) selected.delete(id);
    else selected.add(id);
  }
  function request(capture) {
    if (!capture?.fruit_selection_required || !obs.capture_token || capture.capture_token !== obs.capture_token)
      throw new Error('照片已更新，请重新选择水果。');
    const ids = active.eligible.filter((item) => selected.has(item.id)).map((item) => item.id);
    if (!ids.length || ids.length !== selected.size) throw new Error('请先选中要估重的水果。');
    return { capture_token: obs.capture_token, instance_ids: ids };
  }
  return {
    items, groups, selected, switchGroup, toggle, selectAll, clear: () => selected.clear(), request, snapshot,
    get active() { return active; },
  };
}

const $ = (id) => document.getElementById(id);
function button(text, action) {
  const node = document.createElement('button');
  node.type = 'button';
  node.textContent = text;
  node.onclick = action;
  return node;
}

export function mountFruitPicker(obs, preferred, repaint, previous) {
  const state = fruitSelection(obs, preferred, previous);
  const { groups, selected } = state;
  const multi = groups.length > 1;
  const tabs = $('fruitTypes'), list = $('fruitNumbers');
  tabs.hidden = !multi;
  $('fruitHint').textContent = multi ? '点选图中的水果，每次可选同一种。' : '点图或编号，选中或取消。';
  const tabButtons = groups.map(({ label, members, eligible }) => {
    const tab = button(nameOf(label) + ' · ' + members.length, () => {
      state.switchGroup(label);
      render();
    });
    tab.disabled = !eligible.length;
    tab.setAttribute('aria-controls', 'fruitNumbers');
    return tab;
  });
  tabs.replaceChildren(...tabButtons);
  const buttons = state.items.map(({ number, label, id, disabledReason }) => {
    const control = button(String(number), () => toggle(id));
    control.setAttribute('aria-label', number + ' 号' + nameOf(label) + (disabledReason ? '，' + disabledReason : ''));
    control.disabled = !!disabledReason;
    control.dataset.fruitId = id;
    control.append(icon('check'));
    return control;
  });
  list.replaceChildren(...buttons);
  $('selectAllFruit').onclick = () => { state.selectAll(); render(); };
  $('clearFruit').onclick = () => { state.clear(); render(); };
  function toggle(id) {
    state.toggle(id);
    render();
  }
  function render() {
    const group = state.active;
    tabButtons.forEach((tab, i) => tab.setAttribute('aria-pressed', String(groups[i] === group)));
    buttons.forEach((control, i) => {
      const item = state.items[i];
      control.hidden = item.label !== group.label;
      control.setAttribute('aria-pressed', String(selected.has(item.id)));
    });
    $('chosenFruit').textContent = nameOf(group.label) + ' · 已选 ' + selected.size + ' 颗';
    $('selectAllFruit').disabled = selected.size === group.eligible.length;
    $('clearFruit').disabled = !selected.size;
    $('confirmFruit').disabled = !selected.size;
    $('confirmFruit').textContent = '确认选择 · ' + selected.size + ' 颗';
    const reasons = [...new Set(state.items.map((item) => item.disabledReason).filter(Boolean))];
    $('omittedFruit').textContent = !group.eligible.length
      ? '没有可估重的水果，请换张照片或重拍。'
      : reasons.length ? '灰色编号已排除（' + reasons.join('、') + '）' : '';
    repaint(state);
  }
  render();
  return { items: state.items, request: state.request, toggle };
}
