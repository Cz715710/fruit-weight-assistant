import { fruitNumber, moveLine } from './domain.js';

export function raster(source) {
  // Use decoded dimensions, including the browser's EXIF rotation. Layout
  // dimensions are unrelated to the camera frame and may exist before it does.
  const width = source.videoWidth ?? source.naturalWidth ?? source.width;
  const height = source.videoHeight ?? source.naturalHeight ?? source.height;
  if (!width || !height) throw new Error('还没有拍到画面，请再试一次。');
  const ratio = Math.min(1, 1400 / Math.max(width, height)),
    c = document.createElement('canvas');
  c.width = Math.round(width * ratio);
  c.height = Math.round(height * ratio);
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('照片处理失败，请换一张较小的照片。');
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(source, 0, 0, c.width, c.height);
  return c;
}
function checkResolution(frame) {
  // Match orders.DEFAULT_CONFIG before creating a new order.
  if (Math.min(frame.width, frame.height) < 320)
    throw new Error('照片分辨率过低，请选择短边至少 320 像素的原图，或重新拍摄。');
  return frame;
}
export async function decode(source) {
  const file = source instanceof Blob;
  if (file) {
    if (!source.size) throw new Error('照片文件为空，请重新选择原图。');
    if (source.type && source.type !== 'application/octet-stream' && !source.type.startsWith('image/'))
      throw new Error('请选择照片，例如 JPEG 或 PNG 文件。');
  }
  const img = new Image();
  const url = file ? URL.createObjectURL(source) : source;
  try {
    img.src = url;
    try {
      await img.decode();
    } catch {
      if (file && (/^image\/hei[cf]/i.test(source.type) || /\.hei[cf]$/i.test(source.name)))
        throw new Error('无法读取这张 HEIC 照片，请转成 JPEG 后再试，或直接拍摄。');
      throw new Error('照片读取失败，请重新选择原图或改用 JPEG、PNG 格式。');
    }
    const frame = raster(img);
    return file ? checkResolution(frame) : frame;
  } finally {
    if (file) URL.revokeObjectURL(url);
  }
}
function shape(points) {
  const path = new Path2D();
  points?.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
  path.closePath();
  return path;
}

// Hit testing uses the measured vertices, never a bounding box or the display stroke.
function polygonArea(points) {
  let twice = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++)
    twice += points[j][0] * points[i][1] - points[i][0] * points[j][1];
  return Math.abs(twice) / 2;
}
function contains(points, x, y) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [ax, ay] = points[j], [bx, by] = points[i];
    const cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax);
    if (Math.abs(cross) < 1e-6 && (x - ax) * (x - bx) + (y - ay) * (y - by) <= 0) return true;
    if ((ay > y) !== (by > y) && (cross < 0) === (by > ay)) inside = !inside;
  }
  return inside;
}
export function hitContour(contours, x, y) {
  let best = null, area = Infinity;
  for (const { id, polygon } of contours || []) {
    if (!id || !polygon || polygon.length < 3 || !contains(polygon, x, y)) continue;
    // A small selectable part can be nested in the outline of a larger object.
    const size = polygonArea(polygon);
    if (size > 0 && size < area) {
      area = size;
      best = id;
    }
  }
  return best;
}
function rimPath(points) {
  const n = points.length;
  if (n < 8) return shape(points);
  let perimeter = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = points[i], [a, b] = points[(i + 1) % n];
    perimeter += Math.hypot(x - a, y - b);
  }
  // Only compact, near-circular rims get an interpolating curve. Keep straight edges exact.
  if (4 * Math.PI * polygonArea(points) < .88 * perimeter ** 2) return shape(points);
  const path = new Path2D();
  path.moveTo(...points[0]);
  for (let i = 0; i < n; i++) {
    const prev = points[(i + n - 1) % n], a = points[i], b = points[(i + 1) % n],
      next = points[(i + 2) % n];
    path.bezierCurveTo(
      a[0] + (b[0] - prev[0]) / 6, a[1] + (b[1] - prev[1]) / 6,
      b[0] - (next[0] - a[0]) / 6, b[1] - (next[1] - a[1]) / 6, ...b
    );
  }
  path.closePath();
  return path;
}
function drawRim(ctx, points, active, blocked) {
  const path = rimPath(points);
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.fillStyle = active ? (blocked ? '#f7ad5a24' : '#b2ff9130') : '#d6fff412';
  ctx.fill(path);
  ctx.lineWidth = active ? 3.8 : 2.9;
  ctx.strokeStyle = active ? '#0a2b20df' : '#0e3834b8';
  ctx.stroke(path);
  ctx.lineWidth = active ? 2 : 1.35;
  ctx.strokeStyle = active ? (blocked ? '#ffd38d' : '#d6ff8d') : '#d9fffa';
  ctx.stroke(path);
  ctx.restore();
}
function dot(ctx, x, y, r, color) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
}
export function paint(canvas, photo, { items = [], picked, ref, contours = [], line, label, preview, blocked, focus, zoom = 1 } = {}) {
  if (!photo) return;
  if (photo.width !== canvas.width || photo.height !== canvas.height) {
    canvas.width = photo.width;
    canvas.height = photo.height;
  }
  const ctx = canvas.getContext('2d');
  ctx.drawImage(photo, 0, 0);
  const u = canvas.width / ((canvas.clientWidth || canvas.width) * zoom);
  ctx.save();
  ctx.scale(u, u);
  const W = canvas.width / u,
    H = canvas.height / u;
  ctx.save();
  ctx.scale(1 / u, 1 / u);
  const markers = [];
  for (const [i, item] of items.entries()) {
    const points = item.mask;
    const box =
      item.box ||
      (points?.length
        ? [0, 1]
            .map((k) => Math.min(...points.map((p) => p[k])))
            .concat([0, 1].map((k) => Math.max(...points.map((p) => p[k]))))
        : null);
    if (!box) continue;
    const [x, y, x2, y2] = box;
    const chosen = picked?.has(item.id);
    const excluded = picked && item.disabledReason;
    if (picked && item.polygon?.length >= 3) {
      const outline = shape(item.polygon);
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.fillStyle = chosen ? '#aefcb31a' : excluded ? '#17211e88' : '#14292051';
      ctx.fill(outline);
      if (!chosen) ctx.setLineDash([5 * u, 4 * u]);
      ctx.lineWidth = (chosen ? 4 : 2.6) * u;
      ctx.strokeStyle = '#0c291fc2';
      ctx.stroke(outline);
      ctx.lineWidth = (chosen ? 2.4 : 1.3) * u;
      ctx.strokeStyle = chosen ? '#d6ff8d' : excluded ? '#cdd5d3' : '#ffffff';
      ctx.stroke(outline);
      ctx.restore();
    } else {
      ctx.lineWidth = (focus === i ? 3 : 1.8) * u;
      ctx.strokeStyle = focus === i ? '#d6ff8d' : '#fffef0';
      if (points?.length) ctx.stroke(shape(points));
      else ctx.strokeRect(x, y, x2 - x, y2 - y);
    }
    const px = (x + x2) * 0.5,
      py = (y + y2) * 0.5;
    markers.push([px / u, py / u]);
    if (picked || focus === i) dot(ctx, px, py, u * 14, chosen || focus === i ? '#d6ff8d' : '#293d36');
    dot(ctx, px, py, u * 12, excluded ? '#596563' : picked && !chosen ? '#ffffff' : '#0a3228ed');
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = picked && !chosen && !excluded ? '#0a3228' : 'white';
    ctx.font = '600 ' + 13 * u + 'px system-ui';
    ctx.fillText(String(fruitNumber(item, i)), px, py);
  }
  if (preview && !ref) {
    ctx.strokeStyle = '#ffe797';
    ctx.lineWidth = 2 * u;
    ctx.setLineDash([6 * u, 4 * u]);
    const [l, t, r, b] = preview;
    ctx.strokeRect(l * canvas.width, t * canvas.height, (r - l) * canvas.width, (b - t) * canvas.height);
  }
  ctx.restore();
  const peers = [];
  if (!line) {
    for (const option of contours) {
      if (option.id === ref?.id || !(option.polygon?.length >= 3)) continue;
      const poly = option.polygon.map(([x, y]) => [x / u, y / u]);
      drawRim(ctx, poly, false, false);
      const xs = poly.map(([x]) => x), ys = poly.map(([, y]) => y);
      peers.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]);
    }
  }
  if ((line || ref?.measurement_line)?.length === 2) {
    const [a, b] = (line || ref.measurement_line).map((p) => p.map((x) => x / u));
    if (!line) {
      const outline = contours.find((item) => item.id === ref.id)?.polygon || ref.polygon;
      const poly = outline?.map((p) => p.map((x) => x / u));
      ctx.strokeStyle = blocked ? '#ffd38d' : '#d6ff8d';
      ctx.fillStyle = blocked ? '#f7ad5a24' : '#b2ff9130';
      ctx.lineWidth = 1.5;
      if (poly?.length >= 3 && contours.length) {
        drawRim(ctx, poly, true, blocked);
      } else if (poly?.length >= 3) {
        ctx.stroke(shape(poly));
        ctx.fill(shape(poly));
      } else if (ref.object_box) {
        const [l, t, r, bottom] = ref.object_box.map((n) => n / u);
        ctx.strokeRect(l, t, r - l, bottom - t);
      }
    }
    // Keep the touch target large but leave the actual rim visible on small photos.
    const grip = Math.min(8, Math.max(4, Math.hypot(a[0]-b[0], a[1]-b[1]) * .21));
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.lineWidth = grip * .625;
    ctx.strokeStyle = '#10291c';
    ctx.stroke();
    ctx.lineWidth = grip * .3125;
    ctx.strokeStyle = blocked ? '#ffd38d' : '#d6ff8d';
    ctx.stroke();
    for (const p of [a, b]) {
      dot(ctx, ...p, grip, '#12382c');
      dot(ctx, ...p, grip * .68, blocked ? '#ffd38d' : '#daff80');
    }
    if (label) {
      ctx.font = '600 14px system-ui';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const w = Math.min(W - 8, ctx.measureText(label).width + 24);
      // Try both sides of the measured edge. Fruit numbers and handles must remain readable.
      const cx = (a[0] + b[0]) / 2,
        cy = (a[1] + b[1]) / 2;
      const vertical = Math.abs(a[1] - b[1]) > Math.abs(a[0] - b[0]);
      const candidates = [1, -1].map((side) => [
        cx + (vertical ? side * (w / 2 + 16) : 0),
        cy + (vertical ? 0 : side * 32),
      ]);
      const position = candidates.find(
        ([x, y]) =>
          x >= w / 2 + 4 &&
          x <= W - w / 2 - 4 &&
          y >= 20 &&
          y <= H - 20 &&
          peers.every(([l, t, r, b]) => x + w / 2 + 4 < l || x - w / 2 - 4 > r || y + 20 < t || y - 20 > b) &&
          [...markers, a, b].every(([px, py]) => Math.abs(px - x) > w / 2 + 14 || Math.abs(py - y) > 30)
      );
      if (!position) {
        ctx.restore();
        return;
      } // The measurement remains visible in the panel.
      const [x, y] = position;
      ctx.fillStyle = '#122e24f5';
      ctx.beginPath();
      ctx.roundRect(x - w / 2, y - 16, w, 32, 16);
      ctx.fill();
      ctx.fillStyle = 'white';
      ctx.fillText(label, x, y, w - 16);
    }
  }
  ctx.restore();
}

// Source coordinates for the model, CSS pixels for finger targets and tap slop.
export function imagePoint(canvas, event) {
  const { left, top, width, height } = canvas.getBoundingClientRect();
  if (!width || !height || !canvas.width || !canvas.height) return null;
  const sx = canvas.width / width, sy = canvas.height / height;
  const { clientX, clientY } = event;
  const x = (clientX - left) * sx, y = (clientY - top) * sy;
  return Number.isFinite(x) && Number.isFinite(y) ? { x, y, sx, sy, clientX, clientY } : null;
}

// The dialog slides in by 12 CSS pixels. Only movement of the pointer itself
// counts as a drag, even if the canvas is still moving under the finger.
export function dragDelta(origin, point) {
  const x = point.clientX - origin.clientX, y = point.clientY - origin.clientY;
  return { dx: x * origin.sx, dy: y * origin.sy, distance: Math.hypot(x, y) };
}

function sameLine(a, b) {
  return a.every(([x, y], i) => x === b[i][0] && y === b[i][1]);
}

export function lineEditor(canvas, read, onChange, onSelect, magnify) {
  let drag;
  canvas.onpointerdown = (e) => {
    const state = read();
    if (!state || drag || e.button !== 0 || e.isPrimary === false) return;
    const point = imagePoint(canvas, e);
    if (!point) return;
    const { line, ref } = state, { x, y, sx, sy } = point;
    let hit = !state.edited && onSelect && hitContour(state.contours, x, y);
    if (hit === ref?.id) hit = null;
    let end = null, canDrag = false;
    if (line?.length === 2) {
      const [[ax, ay], [bx, by]] = line.map(([a, b]) => [(a - x) / sx, (b - y) / sy]);
      const distances = [Math.hypot(ax, ay), Math.hypot(bx, by)];
      const near = distances[0] < distances[1] ? 0 : 1;
      const dx = bx - ax, dy = by - ay;
      const t = Math.max(0, Math.min(1, -(ax * dx + ay * dy) / (dx * dx + dy * dy || 1)));
      const separation = Math.hypot(ax + t * dx, ay + t * dy);
      // Short coin diameters can fit entirely inside the two 24px touch targets.
      const middle = t >= 1 / 3 && t <= 2 / 3;
      end = !middle && distances[near] <= 24 && !e.shiftKey ? near : null;
      // Keep handles draggable, but don't let the invisible touch padding eat adjacent taps.
      if (separation <= 3 || distances[near] <= 8) hit = null;
      // Touch swipes from a neighboring outline cannot move the old handle.
      // A precise mouse still supports drag-through within the original hit area.
      canDrag = (!hit || e.pointerType !== 'touch') && (separation <= 24 || (e.pointerType !== 'touch' && !state.edited &&
        ref?.polygon && contains(ref.polygon, x, y)));
    }
    if (!hit && !canDrag) return;
    canvas.setPointerCapture(e.pointerId);
    const lens = canDrag && end != null && e.pointerType === 'touch' ? magnify : null;
    drag = { id: e.pointerId, origin: point, line, end, hit, canDrag, lens, previous: state.edited, key: state.key,
      slop: e.pointerType === 'touch' ? 3 : 1 };
    lens?.(line[end], e);
  };
  function cancel() {
    const d = drag;
    drag = null;
    if (!d) return;
    d.lens?.(null);
    if (canvas.hasPointerCapture?.(d.id)) canvas.releasePointerCapture(d.id);
    const state = read();
    if (d.moved && state && state.key === d.key) onChange(d.previous);
  }
  function update(e, final) {
    const d = drag;
    if (!d || d.id !== e.pointerId) return;
    const state = read(), point = imagePoint(canvas, e);
    if (!state || state.key !== d.key || !point) return cancel();
    if (final) {
      drag = null;
      d.lens?.(null);
    }
    const { dx, dy, distance } = dragDelta(d.origin, point);
    if (d.hit && distance > 6) d.hit = null;
    if (d.hit) {
      if (final && !state.edited && d.hit !== state.ref?.id &&
          hitContour(state.contours, point.x, point.y) === d.hit) onSelect(d.hit);
      return;
    }
    if (!d.canDrag || (!d.moved && distance < d.slop)) return;
    const line = moveLine(d.line, d.end, dx, dy, canvas.width, canvas.height);
    if (!final) d.lens?.(line[d.end], e);
    if (sameLine(line, d.line) && final) {
      if (d.moved) onChange(d.previous);
      return;
    }
    d.moved = true;
    if (final) onChange(line);
    else onChange(line, true);
  }
  canvas.onpointermove = (e) => update(e, false);
  canvas.onpointerup = (e) => update(e, true);
  canvas.onpointercancel = canvas.onlostpointercapture = (e) => {
    if (e.pointerId === drag?.id) cancel();
  };
  canvas.onblur = cancel;
  canvas.onkeydown = (e) => {
    if (drag && e.key === 'Escape') {
      e.preventDefault();
      return cancel();
    }
    const delta = { ArrowUp: [0, -3], ArrowDown: [0, 3], ArrowLeft: [-3, 0], ArrowRight: [3, 0] }[e.key];
    const state = read();
    if (!delta || state?.line?.length !== 2) return;
    e.preventDefault();
    if (drag) return;
    const line = moveLine(state.line, e.shiftKey ? 0 : e.altKey ? 1 : null, ...delta, canvas.width, canvas.height);
    if (!sameLine(line, state.line)) onChange(line);
  };
}

export function bindCamera({ accept, report, canDrop }) {
  const el = (id) => document.getElementById(id),
    cam = el('camera'),
    snap = el('snap'),
    hint = el('cameraHint'),
    video = cam.querySelector('video');
  let session;
  function choose(kind, view) {
    const picker = el(kind);
    picker.dataset.stage = view;
    picker.click();
  }
  const stop = stream => stream?.getTracks().forEach(track => track.stop());
  function release() {
    const previous = session;
    session = null;
    snap.disabled = true;
    video.oncanplay = video.onresize = video.onerror = null;
    stop(previous?.stream);
    video.pause();
    video.srcObject = null;
  }
  function close() {
    release();
    if (cam.open) cam.close();
  }
  // A queued close event may belong to a dialog already opened again.
  cam.addEventListener('close', () => { if (!cam.open) release(); });
  window.addEventListener('pagehide', close);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && cam.open) close();
  });
  function fallback(picker) {
    const view = cam.dataset.stage;
    close();
    // Remain in the original click so mobile browsers allow the native picker.
    choose(picker, view);
  }
  el('cameraAlbum').onclick = () => fallback('quickUpload');
  el('cameraNative').onclick = () => fallback('quickCamera');

  function unavailable(owner, message) {
    if (owner !== session || !cam.open) return;
    release();
    if (owner.mobile) {
      hint.textContent = message;
      snap.hidden = true;
      cam.dataset.state = 'failed';
    } else {
      cam.close();
      report(message + '也可以上传照片。');
      el('notice')?.scrollIntoView({ block: 'nearest' });
    }
  }
  async function shoot(view = 'first') {
    if (cam.open) return;
    if (session) release();
    if (window.isSecureContext === false || !navigator.mediaDevices?.getUserMedia || !cam.showModal)
      return choose('quickCamera', view);
    const owner = { mobile: matchMedia('(pointer: coarse), (max-width: 700px)').matches, view };
    session = owner;
    cam.dataset.mobile = String(owner.mobile);
    cam.dataset.stage = view;
    cam.dataset.state = 'opening';
    hint.textContent = '正在打开相机…';
    snap.hidden = false;
    snap.disabled = true;
    cam.showModal();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 } },
        audio: false,
      });
      if (session !== owner || !cam.open) return stop(stream);
      owner.stream = stream;
      const ended = () => unavailable(owner, '相机已中断，请重新打开。');
      for (const track of stream.getVideoTracks()) track.addEventListener('ended', ended);
      video.onerror = ended;
      video.srcObject = stream;
      await video.play();
      if (session !== owner || !cam.open) return;
      const ready = () => {
        if (session !== owner || !cam.open) return;
        snap.disabled = video.readyState < 2 || !video.videoWidth || !video.videoHeight;
        hint.textContent = snap.disabled ? '正在等待相机画面…' : '';
        cam.dataset.state = snap.disabled ? 'opening' : 'ready';
      };
      video.oncanplay = video.onresize = ready;
      ready();
    } catch (error) {
      const denied = error.name === 'NotAllowedError' || error.name === 'SecurityError';
      unavailable(owner, denied ? '相机权限未开启，请在浏览器中允许使用相机。' : '相机暂时不可用，请检查是否被其他应用占用。');
    }
  }
  snap.onclick = () => {
    if (!session || !cam.open || snap.disabled) return;
    const { view } = session;
    let frame;
    try {
      if (video.readyState < 2) throw new Error('还没有拍到画面，请再试一次。');
      frame = checkResolution(raster(video));
    } catch (error) {
      hint.textContent = error.message || '拍摄失败，请再试一次。';
      return;
    }
    close();
    accept(frame, view);
  };
  for (const id of ['quickCamera', 'quickUpload'])
    el(id).onchange = (e) => {
      const file = e.target.files?.[0], stage = e.target.dataset.stage || 'first';
      e.target.value = '';
      delete e.target.dataset.stage;
      if (file) accept(file, stage);
    };
  const mask = document.querySelector('.drop-mask');
  const allowed = () => canDrop() && !document.querySelector('dialog[open]');
  window.addEventListener('dragover', (e) => {
    if (!e.dataTransfer?.types.includes('Files')) return;
    e.preventDefault();
    mask.hidden = !allowed();
  });
  window.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) mask.hidden = true;
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    mask.hidden = true;
    const file = e.dataTransfer?.files[0];
    if (allowed() && file) accept(file, 'first');
  });
  window.addEventListener('paste', (e) => {
    const file = e.clipboardData?.files[0];
    if (allowed() && file?.type.startsWith('image/')) {
      e.preventDefault();
      accept(file, 'first');
    }
  });
  return { shoot, upload: (view = 'first') => choose('quickUpload', view) };
}
