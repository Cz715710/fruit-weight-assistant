// Only the 48px-wide strip over the measurement captures a drag. The rest
// of the photograph is available for native scrolling and pinch zoom.
export function placeGrip(grip, canvas, line) {
  grip.hidden = !line || line.length !== 2 || !canvas.clientWidth || !canvas.clientHeight;
  if (grip.hidden) return;
  const [[x, y], [x2, y2]] = line.map(([a, b]) => [
    a * canvas.clientWidth / canvas.width, b * canvas.clientHeight / canvas.height,
  ]);
  Object.assign(grip.style, {
    left: x - 24 + 'px', top: y - 24 + 'px',
    width: Math.hypot(x2 - x, y2 - y) + 48 + 'px',
    transform: 'rotate(' + Math.atan2(y2 - y, x2 - x) + 'rad)',
  });
}

// Some phone browsers resize only the visual viewport as the keyboard opens.
// Move the composer just enough to expose the send button, never on user scroll.
export function followKeyboard(field) {
  const view = window.visualViewport;
  let frame;
  function schedule() {
    if (document.activeElement !== field || !matchMedia('(pointer: coarse)').matches) return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      if (document.activeElement !== field || view?.scale > 1) return;
      const bounds = field.form.getBoundingClientRect();
      const top = view?.offsetTop || 0;
      const excess = bounds.bottom + 12 - top - (view?.height || innerHeight);
      if (excess > 0) window.scrollBy({ top: Math.ceil(excess), behavior: 'instant' });
    });
  }
  field.addEventListener('focus', schedule);
  field.addEventListener('input', schedule);
  (view || window).addEventListener('resize', schedule);
}

// Keep the original raster and endpoints unchanged. Only the displayed canvas
// moves, so imagePoint() continues to map taps into source pixels after a pinch.
export function pinchView(canvas, resetButton, cancelLine, redraw) {
  const stage = canvas.parentElement;
  if (!stage || !resetButton) return { scale: 1, reset() {} };
  const fingers = new Map();
  let pinch, scale = 1, x = 0, y = 0;
  function apply() {
    canvas.style.transform = scale === 1 ? '' : 'translate(' + x + 'px,' + y + 'px) scale(' + scale + ')';
    resetButton.hidden = scale === 1;
  }
  function reset() {
    fingers.clear();
    pinch = null;
    scale = 1;
    x = y = 0;
    apply();
  }
  function pair() {
    const [a, b] = fingers.values();
    return {
      x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2,
      span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
    };
  }
  stage.addEventListener('pointerdown', event => {
    if (event.pointerType !== 'touch') return;
    fingers.set(event.pointerId, event);
    if (fingers.size === 1) return;
    event.stopPropagation();
    if (fingers.size !== 2) return;
    cancelLine();
    for (const id of fingers.keys()) stage.setPointerCapture(id);
    const bounds = stage.getBoundingClientRect();
    pinch = { ...pair(), scale, dx: x, dy: y,
      cx: bounds.left + bounds.width / 2, cy: bounds.top + bounds.height / 2,
      width: bounds.width, height: bounds.height };
  }, true);
  stage.addEventListener('pointermove', event => {
    if (!fingers.has(event.pointerId)) return;
    fingers.set(event.pointerId, event);
    if (!pinch || fingers.size !== 2) return;
    const now = pair();
    scale = Math.max(1, Math.min(6, pinch.scale * now.span / pinch.span));
    const limit = (v, size) => Math.sign(v) * Math.min(Math.abs(v), Math.max(size / 2, 0));
    const ratio = scale / pinch.scale;
    x = limit(now.x - pinch.cx - (pinch.x - pinch.cx - pinch.dx) * ratio,
      canvas.clientWidth * scale - pinch.width);
    y = limit(now.y - pinch.cy - (pinch.y - pinch.cy - pinch.dy) * ratio,
      canvas.clientHeight * scale - pinch.height);
    apply();
    redraw();
  }, true);
  function finish(event) {
    if (!fingers.delete(event.pointerId)) return;
    pinch = null;
  }
  stage.addEventListener('pointerup', finish, true);
  stage.addEventListener('pointercancel', finish, true);
  resetButton.onclick = () => {
    cancelLine();
    reset();
    redraw();
  };
  return { reset, get scale() { return scale; } };
}

// Sample the source, not the already painted markers. The crosshair is
// centred on the real endpoint even when the user grips it off centre.
export function touchLens(canvas, source) {
  let lens;
  return (point, event) => {
    if (!point) {
      if (lens) lens.hidden = true;
      return;
    }
    const image = source();
    if (!image || !canvas.closest) return;
    if (!lens) {
      lens = document.createElement('canvas');
      lens.className = 'touch-lens';
      lens.setAttribute('aria-hidden', 'true');
      lens.width = lens.height = 216;
      (canvas.closest('dialog') || document.body).append(lens);
    }
    const view = window.visualViewport;
    const left = view?.offsetLeft || 0, top = view?.offsetTop || 0;
    const width = view?.width || innerWidth, height = view?.height || innerHeight;
    const d = Math.min(108, width * .32, height * .32);
    const x = Math.min(left + width - d - 6, Math.max(left + 6, event.clientX - d / 2));
    const y = event.clientY - top > d + 50
      ? event.clientY - d - 44 : event.clientY + 54;
    lens.hidden = false;
    Object.assign(lens.style, {
      left: x + 'px', top: Math.min(top + height - d - 6, Math.max(y, top + 6)) + 'px',
      width: d + 'px', height: d + 'px',
    });
    const ctx = lens.getContext('2d');
    const span = d * image.width / (3.4 * canvas.getBoundingClientRect().width);
    ctx.fillStyle = '#183b31';
    ctx.fillRect(0, 0, 216, 216);
    ctx.drawImage(image, point[0] - span / 2, point[1] - span / 2, span, span, 0, 0, 216, 216);
    ctx.beginPath();
    for (const [dx, dy] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) {
      ctx.moveTo(108 + dx * 5, 108 + dy * 5);
      ctx.lineTo(108 + dx * 45, 108 + dy * 45);
    }
    ctx.strokeStyle = '#042419';
    ctx.lineWidth = 7;
    ctx.stroke();
    ctx.strokeStyle = '#dbff84';
    ctx.lineWidth = 3;
    ctx.stroke();
  };
}
