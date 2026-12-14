import { dragDelta, imagePoint, paint } from './photo.js';
import { lengthText, moveLine } from './domain.js';
import { touchLens, pinchView } from './touch.js';

// Work in the original raster, even when the dialog shrinks a portrait photo.
// Nothing is submitted until the shopper accepts the two endpoints.
export function linePicker() {
  const el = (id) => document.getElementById(id);
  const dialog = el('linePicker'),
    canvas = el('pickCanvas'),
    submit = el('checkPick');
  let photo,
    accept,
    drag,
    cursor,
    points = [];
  const magnify = touchLens(canvas, () => photo);
  const zoom = pinchView(canvas, el('resetZoom'), cancel, redraw);
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const units = () => canvas.width / (canvas.getBoundingClientRect().width || canvas.width);
  const bounded = (x, y) =>
    [x, y].map((v, i) => Math.max(0, Math.min((i ? canvas.height : canvas.width) - 1, Math.round(v))));
  function redraw() {
    if (!photo || !dialog.open) return;
    const ready = points.length === 2;
    const valid = ready && distance(...points) >= 8;
    submit.disabled = !valid || !!drag;
    for (const button of el('pickCoins').children) button.disabled = submit.disabled;
    el('clearPick').disabled = !points.length;
    el('pickHint').textContent = valid
      ? '拖动端点可微调'
      : ready
        ? '两点太近，请拉开端点'
        : points.length
          ? '点选另一端'
          : globalThis.matchMedia?.('(any-pointer: coarse)').matches
            ? '点两端或拖出标线，可双指缩放'
            : '点选两端，或直接拖出标线';
    paint(canvas, photo, { ref: ready ? { measurement_line: points } : null, zoom: zoom.scale });
    const ctx = canvas.getContext('2d'),
      scale = units();
    if (points.length === 1) {
      ctx.beginPath();
      ctx.arc(...points[0], 7 * scale, 0, 2 * Math.PI);
      ctx.fillStyle = '#daff80';
      ctx.fill();
      ctx.lineWidth = 2 * scale;
      ctx.strokeStyle = '#12382c';
      ctx.stroke();
    }
    if (cursor) {
      const [x, y] = cursor,
        w = 12 * scale;
      ctx.beginPath();
      ctx.moveTo(x - w, y);
      ctx.lineTo(x + w, y);
      ctx.moveTo(x, y - w);
      ctx.lineTo(x, y + w);
      ctx.strokeStyle = '#12382c';
      ctx.lineWidth = 4 * scale;
      ctx.stroke();
      ctx.strokeStyle = 'white';
      ctx.lineWidth = 2 * scale;
      ctx.stroke();
    }
  }
  function clear() {
    magnify(null);
    const d = drag;
    drag = cursor = null;
    if (d && canvas.hasPointerCapture?.(d.id)) canvas.releasePointerCapture(d.id);
    points = [];
    redraw();
  }
  canvas.onpointerdown = (e) => {
    if (!photo || !dialog.open || drag || e.button !== 0 || e.isPrimary === false) return;
    const origin = imagePoint(canvas, e);
    if (!origin) return;
    const before = points.slice();
    let index = 1;
    if (points.length === 2) {
      const { x, y, sx, sy } = origin;
      const distances = points.map(([a, b]) => Math.hypot((a - x) / sx, (b - y) / sy));
      index = distances[0] < distances[1] ? 0 : 1;
      if (distances[index] > 24) return;
    } else {
      points.push(bounded(origin.x, origin.y));
    }
    const slop = e.pointerType === 'touch' ? (before.length ? 3 : 6) : 1;
    const show = e.pointerType === 'touch';
    drag = { id: e.pointerId, before, index, origin, cursor, slop, show };
    cursor = null;
    canvas.setPointerCapture(e.pointerId);
    if (show) magnify(points[index] || points[0], e);
    redraw();
  };
  function cancel() {
    magnify(null);
    const d = drag;
    if (!d) return;
    drag = null;
    if (canvas.hasPointerCapture?.(d.id)) canvas.releasePointerCapture(d.id);
    points = d.before;
    cursor = d.cursor;
    redraw();
  }
  function update(e, final) {
    const d = drag;
    if (!d || d.id !== e.pointerId) return;
    const p = imagePoint(canvas, e);
    if (!p || !dialog.open) return cancel();
    const { dx, dy, distance } = dragDelta(d.origin, p);
    if (d.moved || distance >= d.slop) {
      d.moved = true;
      // Grab anywhere inside a handle without jumping to the pointer's center.
      if (d.before.length === 2)
        points = moveLine(d.before, d.index, dx, dy, canvas.width, canvas.height);
      else points[d.index] = bounded(p.x, p.y);
    }
    if (final) {
      drag = null;
      magnify(null);
    } else if (d.show) magnify(points[d.index] || points[0], e);
    redraw();
  }
  canvas.onpointermove = e => update(e, false);
  canvas.onpointerup = e => update(e, true);
  canvas.onpointercancel = canvas.onlostpointercapture = e => {
    if (drag?.id === e.pointerId) cancel();
  };
  canvas.onblur = cancel;
  canvas.onkeydown = (e) => {
    if (!photo || !dialog.open) return;
    if (drag) {
      if (e.key === 'Escape') {
        e.preventDefault();
        cancel();
      }
      return;
    }
    if (e.repeat && [' ', 'Enter', 'Backspace'].includes(e.key)) return e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key];
    if (dir) {
      if (points.length === 2) {
        points = moveLine(points, e.shiftKey ? 0 : e.altKey ? 1 : null, ...dir, canvas.width, canvas.height);
      } else {
        cursor ||= [canvas.width / 2, canvas.height / 2];
        cursor = bounded(cursor[0] + dir[0] * step, cursor[1] + dir[1] * step);
      }
    } else if (e.key === 'Backspace') cursor = points.pop() || cursor;
    else if ((e.key === 'Enter' || e.key === ' ') && points.length < 2) {
      cursor ||= bounded(canvas.width / 2, canvas.height / 2);
      points.push(cursor);
      if (points.length === 2) cursor = null;
    } else return;
    e.preventDefault();
    redraw();
  };
  el('clearPick').onclick = () => {
    clear();
    canvas.focus();
  };
  function finish(code) {
    if (!dialog.open || drag || submit.disabled || !accept) return;
    const done = accept,
      line = points.slice();
    accept = null;
    dialog.close();
    done(line, code);
  }
  submit.onclick = () => finish();
  el('pickCoins').onclick = (event) => {
    const button = event.target.closest('button[data-code]');
    if (button && !button.disabled) finish(button.dataset.code);
  };
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    photo = accept = null;
    zoom.reset();
    clear();
    canvas.width = canvas.height = 1;
  });
  new ResizeObserver(() => {
    if (!dialog.open) return;
    cancel();
    zoom.reset();
    redraw();
  }).observe(canvas);
  return (source, done, coins = []) => {
    photo = source;
    accept = done;
    canvas.width = source.width;
    canvas.height = source.height;
    el('pickCoinPanel').hidden = !coins.length;
    el('pickCoins').replaceChildren(...coins.map(({ code, label, length_mm }) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.code = code;
      button.disabled = true;
      const name = document.createElement('span'), size = document.createElement('strong');
      name.textContent = label.replace(/硬币$/, '');
      size.textContent = lengthText(length_mm);
      button.setAttribute('aria-label', name.textContent + '，直径' + length_mm + '毫米，同一平面，直接估重');
      button.append(name, size);
      return button;
    }));
    submit.textContent = coins.length ? '其他参照或不确定，交给 DeepSeek' : '让 DeepSeek 核对';
    submit.classList.toggle('primary', !coins.length);
    submit.classList.toggle('secondary', !!coins.length);
    dialog.showModal();
    zoom.reset();
    clear();
  };
}
