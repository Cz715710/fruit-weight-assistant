import test from 'node:test';
import assert from 'node:assert/strict';
import { bindCamera, decode, raster } from '../web/ui/photo.js';

function replace(t, key, value) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, key);
  Object.defineProperty(globalThis, key, { value, configurable: true });
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor);
    else delete globalThis[key];
  });
}
function surface() {
  const canvas = {};
  canvas.getContext = () => ({
    fillRect() {},
    drawImage(...args) { canvas.draw = args; },
  });
  return canvas;
}
function target() {
  const listeners = {};
  return {
    dataset: {}, clicks: 0,
    addEventListener(name, fn) { listeners[name] = fn; },
    emit(name) { listeners[name]?.(); },
    click() { this.clicks++; this.onclick?.(); },
  };
}
function stream() {
  const track = { ...target(), stopped: 0, stop() { this.stopped++; } };
  return { track, getTracks: () => [track], getVideoTracks: () => [track] };
}

function rig(t, { mobile = false, secure = true } = {}) {
  const video = {
    ...target(), videoWidth: 1080, videoHeight: 1920, readyState: 4,
    srcObject: null, pause() {}, async play() {},
  };
  const camera = {
    ...target(), open: false, showModal() { this.open = true; }, close() { this.open = false; },
    querySelector() { return video; },
  };
  const nodes = {
    camera, snap: target(), cameraAlbum: target(), cameraNative: target(), cameraHint: target(),
    quickCamera: target(), quickUpload: target(),
  };
  const events = { ...target(), isSecureContext: secure };
  replace(t, 'window', events);
  replace(t, 'document', {
    ...target(), createElement: () => surface(), getElementById: id => nodes[id], querySelector: () => null,
  });
  replace(t, 'matchMedia', () => ({ matches: mobile }));
  const requests = [], accepted = [], errors = [];
  replace(t, 'navigator', { mediaDevices: { getUserMedia: options =>
    new Promise((resolve, reject) => requests.push({ options, resolve, reject })) } });
  const client = bindCamera({
    accept: (frame, view) => accepted.push({frame, view}), report: message => errors.push(message),
    canDrop: () => true,
  });
  return { client, events, requests, accepted, errors, video, ...nodes };
}

test('portrait and landscape captures preserve the full frame, including after rotation', t => {
  replace(t, 'document', {createElement: () => surface()});
  for (const [w, h, width, height] of [[1080,1920,788,1400],[1920,1080,1400,788]]) {
    const video = { videoWidth: w, videoHeight: h, width: 390, height: 650 };
    assert.deepEqual(raster(video).draw, [video, 0, 0, width, height]);
  }
  assert.throws(() => raster({videoWidth: 0, videoHeight: 0, width: 390, height: 650}));
});

test('a late camera permission response cannot replace the stream from a newer session', async t => {
  const {client, camera, requests, video, snap, accepted} = rig(t);
  const first = client.shoot('side');
  camera.close();
  const second = client.shoot('oblique');
  const old = stream(), current = stream();
  requests[1].resolve(current);
  await second;
  requests[0].resolve(old);
  await first;
  camera.emit('close');
  assert.equal(old.track.stopped, 1);
  assert.equal(video.srcObject, current);
  snap.click();
  snap.click();
  assert.equal(current.track.stopped, 1);
  assert.equal(accepted.length, 1);
  assert.equal(accepted[0].view, 'oblique');
});

test('touch preview requests a rear camera without audio and waits for a valid frame', async t => {
  const {client, requests, video, snap, accepted} = rig(t, {mobile:true});
  video.readyState = 0;
  const opening = client.shoot('first');
  assert.equal(requests[0].options.audio, false);
  assert.equal(requests[0].options.video.facingMode.ideal, 'environment');
  requests[0].resolve(stream());
  await opening;
  assert.equal(snap.disabled, true);
  snap.click();
  assert.equal(accepted.length, 0);
  video.readyState = 4;
  video.oncanplay();
  assert.equal(snap.disabled, false);
  snap.click();
  assert.deepEqual(accepted[0].frame.draw, [video,0,0,788,1400]);
});

test('an insecure context uses the native file input without a camera permission request', async t => {
  const {client, requests, quickCamera, accepted} = rig(t, {secure:false});
  const pending = client.shoot('side');
  assert.equal(requests.length, 0);
  await pending;
  assert.equal(quickCamera.clicks, 1);
  quickCamera.onchange({target: Object.assign(quickCamera, {files: []})});
  assert.equal(accepted.length, 0);
});

test('denied permission leaves working album and native camera alternatives for supplementary views', async t => {
  const {client, camera, requests, cameraAlbum, cameraHint, cameraNative, quickUpload, quickCamera, accepted} =
    rig(t, {mobile:true});
  const pending = client.shoot('oblique');
  requests[0].reject({name:'NotAllowedError'});
  await pending;
  assert.ok(camera.open);
  assert.match(cameraHint.textContent, /权限|允许/);
  cameraAlbum.click();
  assert.ok(!camera.open);
  assert.equal(quickUpload.clicks, 1);
  const file = new Blob(['photo'], {type: 'image/jpeg'});
  quickUpload.onchange({target: Object.assign(quickUpload, {files:[file]})});
  assert.deepEqual(accepted, [{frame:file,view:'oblique'}]);
  assert.equal(quickUpload.value, '');
  const next = client.shoot('side');
  cameraNative.click();
  assert.equal(quickCamera.clicks, 1);
  const stale = stream();
  requests[1].resolve(stale);
  await next;
  assert.equal(stale.track.stopped, 1);
});

test('backgrounding the page or losing the device immediately releases hardware', async t => {
  const {client, requests, video, camera, events, snap} = rig(t);
  for (const name of ['visibilitychange', 'pagehide', 'ended']) {
    const pending = client.shoot('first'), live = stream();
    requests.at(-1).resolve(live);
    await pending;
    if (name === 'visibilitychange') {
      document.hidden = true;
      document.emit(name);
      document.hidden = false;
    } else if (name === 'ended') live.track.emit(name);
    else events.emit(name);
    assert.equal(live.track.stopped, 1);
    assert.equal(video.srcObject, null);
    assert.ok(!camera.open && snap.disabled);
  }
});

test('zero-length files, non-images, damaged HEIC and small photos fail with actionable feedback', async t => {
  replace(t, 'document', {createElement: () => surface()});
  const released = [];
  t.mock.method(URL, 'revokeObjectURL', url => released.push(url));
  t.mock.method(URL, 'createObjectURL', () => 'blob:local');
  let fail = true;
  replace(t, 'Image', class {
    naturalWidth = 1200;
    naturalHeight = 300;
    async decode() { if (fail) throw new Error('bad data'); }
  });
  await assert.rejects(decode(new Blob([])), /空/);
  await assert.rejects(decode(new Blob(['x'], {type:'video/mp4'})), /照片|图片/);
  await assert.rejects(decode(new Blob(['x'], {type:'image/heic'})), /HEIC/);
  fail = false;
  await assert.rejects(decode(new Blob(['x'], {type:'image/jpeg'})), /320|分辨率/);
  assert.deepEqual(released, ['blob:local','blob:local']);
});
