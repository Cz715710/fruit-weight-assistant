// Usage: node tests/workspace.browser.cjs http://127.0.0.1:PORT
// Use a disposable --data-dir. This test writes one practice record. No external requests.
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');

async function recordsWorkflow(browser, base) {
  const page = await browser.newPage({
    viewport: { width: 320, height: 720 }, isMobile: true, hasTouch: true, reducedMotion: 'reduce',
  });
  page.setDefaultTimeout(7000);
  const id = 'c'.repeat(32), scope = '/api/orders/' + id, errors = [], writes = [];
  page.on('pageerror', e => errors.push(e.message));
  const ui = name => page.locator('#' + name);
  const order = {
    id, mode: 'real', status: 'awaiting_choice', species: 'orange', order_id: '一号',
    created_at: '2026-01-01T08:10:00Z', updated_at: 'v1', observations: [],
    draft: { stage: 'first', prediction_g: 123.45, instances: [
      { instance_id: 'i2', weight_g: 60, mask: [[50,50],[510,50],[510,510],[50,510]] },
      { instance_id: 'i4', weight_g: 63.45, mask: [[650,50],[1190,50],[1190,510],[650,510]] },
    ] },
    views: [
      { stage: 'first', image_index: 1, used: true,
        reference: { label: '刻度', measurement_line: [[10,850],[456,850]], length_mm: 100 } },
      { stage: 'side', image_index: 2, used: false, reference: {
        plane: { confirmed: true, original_mm: 120 }, length_mm: 114, measurement_line: [[5,5],[100,5]] } },
    ],
  };
  let firstRead = true;
  const photo = await page.request.get(base.origin + '/media/citrus.webp');
  await page.route('**/*', async route => {
    const request = route.request(), { origin, pathname } = new URL(request.url());
    if (origin !== base.origin) return route.abort();
    if (pathname === '/api/config') return route.fulfill({ json: {} });
    if (pathname === '/api/orders/summary') {
      if (firstRead) {
        firstRead = false;
        return route.abort();
      }
      return route.fulfill({ json: { orders: [{ ...order, has_photo: true }] } });
    }
    if (pathname === scope + '/images/1.jpg') return route.fulfill({ response: photo });
    if (request.method() === 'POST') {
      const body = request.postDataJSON();
      const action = pathname.slice(scope.length + 1);
      writes.push({ action, body });
      if (action === 'capture') return route.fulfill({
        status: 409, json: { error: '这张照片已用过。请保持摆放，换一个拍摄方向。' },
      });
      if (action === 'close') {
        Object.assign(order, { status: 'locked', prediction_g: 123.45, updated_at: 'v2' });
      } else if (action === 'verify' || action === 'amend-verify') {
        Object.assign(order, { status: 'verified', gross_g: body.gross_g, tare_g: body.tare_g,
          updated_at: action === 'verify' ? 'v3' : 'v4', truth_g: body.gross_g - body.tare_g });
      } else return route.abort();
      return route.fulfill({ json: order });
    }
    if (pathname === scope) return route.fulfill({ json: order });
    return route.continue();
  });
  await page.goto(base.origin + '/order.html#history');
  await ui('retry').waitFor();
  assert.equal(new URL(page.url()).hash, '#history');
  await ui('retry').tap();
  const record = page.locator('#historyList .record').first();
  await record.waitFor();
  await ui('searchHistory').fill('苹果');
  assert.equal(await ui('recordCount').innerText(), '0 条记录');
  await ui('searchHistory').fill('桔子');
  await ui('statusFilter').selectOption('pending');
  await record.tap();
  await ui('report').waitFor();
  assert.equal(await ui('reportState').innerText(), '待保存');
  assert.equal(await ui('verifyWeight').isVisible(), false);
  assert.doesNotMatch(await ui('resultTitle').innerText(), /高低差/);
  assert.equal(new URL(page.url()).hash, '#order/' + id);
  await page.goBack();
  await record.waitFor();
  assert.equal(await ui('statusFilter').inputValue(), 'pending');
  assert.equal(await ui('searchHistory').inputValue(), '桔子');
  await page.goForward();
  await ui('report').waitFor();
  assert.equal(writes.length, 0);
  await page.reload();
  await ui('report').waitFor();
  const box = await ui('markCanvas').boundingBox();
  await page.touchscreen.tap(box.x + box.width * .73, box.y + box.height * .22);
  assert.equal(await ui('photoTag').innerText(), '4 号 · 63.45 克');
  assert.equal(await page.locator('#fruits .highlighted').count(), 1);
  await ui('viewOriginal').tap();
  assert.equal(await ui('photoTag').innerText(), '柑橘');
  assert.equal(writes.length, 0);
  await ui('oblique').tap();
  const chooser = page.waitForEvent('filechooser');
  await ui('extraUpload').tap();
  await (await chooser).setFiles({ name: 'same.webp', mimeType: 'image/webp', buffer: await photo.body() });
  await ui('notice').waitFor();
  assert.match(await ui('notice').innerText(), /补拍角度/);
  assert.equal(await ui('report').isVisible(), true);
  assert.equal(await ui('total').innerText(), '123.45');
  await ui('closeOrder').tap();
  await ui('verifyWeight').waitFor();
  assert.equal(await ui('reportState').innerText(), '已保存');
  assert.equal(writes[1].body.expected_prediction_g, 123.45);
  assert.equal(writes[1].body.expected_updated_at, 'v1');
  await ui('verifyWeight').tap();
  assert.equal(await ui('grossWeight').inputValue(), '');
  await ui('grossWeight').fill('135');
  await ui('tareWeight').fill('135');
  assert.ok(await ui('saveVerification').isDisabled());
  await ui('tareWeight').fill('10');
  assert.match(await ui('netPreview').innerText(), /125 克/);
  await ui('saveVerification').tap();
  await ui('truth').waitFor();
  assert.equal(await ui('truth').innerText(), '125');
  assert.equal(await ui('delta').innerText(), '估低 1.55 克');
  assert.equal(await ui('reportState').innerText(), '已实称');
  assert.equal(writes[2].body.expected_updated_at, 'v2');
  await ui('navHistory').tap();
  await record.waitFor();
  assert.equal(await ui('statusFilter').inputValue(), 'all');
  await ui('statusFilter').selectOption('verified');
  await record.tap();
  await ui('verifyWeight').tap();
  assert.equal(await ui('tareWeight').inputValue(), '10');
  await ui('grossWeight').fill('136');
  assert.ok(await ui('saveVerification').isDisabled());
  await ui('verifyReason').fill('更正秤读数');
  await ui('saveVerification').tap();
  await page.waitForFunction(() => document.getElementById('truth').textContent === '126');
  assert.equal(writes[3].body.reason, '更正秤读数');
  assert.equal(writes[3].body.expected_updated_at, 'v3');
  await page.reload();
  await ui('truth').waitFor();
  assert.equal(await ui('total').innerText(), '123.45');
  assert.equal(await ui('truth').innerText(), '126');
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  assert.deepEqual(writes.map(w => w.action), ['capture', 'close', 'verify', 'amend-verify']);
  assert.deepEqual(errors, []);
  await page.close();
  console.log('PASS: failed read retry, record search, photo inspection, duplicate angle, save and correct actual weight');
}

async function fruitSelectionRecovery(browser, base) {
  const page = await browser.newPage({
    viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, reducedMotion: 'reduce',
  });
  page.setDefaultTimeout(6500);
  const errors = [], writes = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const id = 'a'.repeat(32), scope = '/api/orders/' + id;
  const version = { reference_input_version: 'fruit', reference_vision_signature: 'fixture' };
  const obs = {
    ...version, stage: 'first', capture_token: 'unselected', fruit_selection_required: true,
    detected_instances: [
      { instance_id: 'i1', label: 'orange', box: [0, 0, 190, 200], truncated: true },
      { instance_id: 'i2', label: 'orange', box: [200, 100, 400, 300] },
      { instance_id: 'i3', label: 'apple', box: [470, 470, 780, 780] },
    ],
  };
  await page.route('**/*', async (route) => {
    const req = route.request(), { origin, pathname } = new URL(req.url());
    if (origin !== base.origin) return route.abort();
    if (pathname === '/api/config') return route.fulfill({ json: { ...version, reference_assist_cloud: true } });
    if (pathname === scope + '/images/1.jpg')
      return route.fulfill({ response: await page.request.get(base.origin + '/media/citrus.webp') });
    if (req.method() === 'POST') {
      writes.push({ pathname, body: req.postDataJSON() });
      if (pathname !== scope + '/select-fruit') return route.abort();
      obs.capture_token = 'selected';
      obs.fruit_selection_required = false;
      obs.detected_instances = obs.detected_instances.slice(2);
    }
    if (pathname === scope || pathname === scope + '/select-fruit') return route.fulfill({
      json: { id, mode: 'real', species: 'auto', status: 'need_reference',
        reference_policy: 'deepseek', observations: [obs] },
    });
    return route.continue();
  });
  const ui = (id) => page.locator('#' + id);
  await page.addInitScript(() => localStorage.setItem('fruit-reference-cloud', 'no'));
  await page.goto(base.origin + '/order.html#reference/' + id);
  await ui('pickFruit').waitFor();
  assert.ok(await page.locator('[data-fruit-id="i1"]').isDisabled());
  await ui('clearFruit').tap();
  assert.ok(await ui('confirmFruit').isDisabled());
  await page.reload();
  await ui('pickFruit').waitFor();
  assert.ok(await ui('confirmFruit').isDisabled());
  const box = await ui('markCanvas').boundingBox();
  await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
  assert.equal(await ui('chosenFruit').innerText(), '苹果 · 已选 1 颗');
  await page.reload();
  await ui('pickFruit').waitFor();
  assert.equal(await ui('chosenFruit').innerText(), '苹果 · 已选 1 颗');
  await ui('fruitTypes').getByRole('button').first().tap();
  assert.ok(await ui('confirmFruit').isDisabled());
  await ui('fruitTypes').getByRole('button').last().tap();
  assert.equal(await ui('chosenFruit').innerText(), '苹果 · 已选 1 颗');
  assert.equal(writes.length, 0);
  await ui('confirmFruit').tap();
  await ui('reference').waitFor();
  await page.reload();
  await ui('reference').waitFor();
  assert.equal(await ui('photoTag').innerText(), '已选择 1 颗');
  assert.equal(writes.length, 1);
  assert.equal(writes[0].pathname, scope + '/select-fruit');
  assert.equal(writes[0].body.capture_token, 'unselected');
  assert.deepEqual(writes[0].body.instance_ids, ['i3']);
  assert.deepEqual(errors, []);
  await page.close();
  console.log('PASS: mixed fruit selection, touch, clipped fruit, offline reload with no extra writes');
}

async function referenceRecovery(browser, base) {
  const page = await browser.newPage({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    reducedMotion: 'reduce',
  });
  page.setDefaultTimeout(6500);
  const id = 'e'.repeat(32),
    scope = '/api/orders/' + id;
  const version = { reference_input_version: 'current', reference_vision_signature: 'current' };
  const assist = {
    ...version,
    capture_token: 'fresh',
    guided: true,
    placement: 'different_surface',
    guidance: { id: 'before', reply: '物品和水果不在同一层。' },
  };
  const obs = {
    ...version,
    stage: 'first',
    capture_token: 'fresh',
    reference_assist: assist,
    reference_options: [],
  };
  const writes = [],
    errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route('**/*', async (route) => {
    const req = route.request(),
      { origin, pathname } = new URL(req.url());
    if (origin !== base.origin) return route.abort();
    if (req.method() === 'POST') {
      if (pathname !== scope + '/reference-assist') {
        errors.push(pathname);
        return route.abort();
      }
      const cmd = req.postDataJSON();
      writes.push(cmd);
      if (cmd.draw_new) {
        obs.reference_options = [{ id: 'edge', measurement_line: cmd.line, label: '长边' }];
        Object.assign(assist, {
          selection_revision: 'after',
          reference_id: 'edge',
          placement: 'same_surface',
          source: 'deepseek',
          guidance: { reply: '这条边多长？' },
        });
      } else if (cmd.find_another) {
        Object.assign(assist, {
          selection_revision: 'question',
          needs_confirmation: true,
          guidance: { reply: '你说的是这个盒盖吗？' },
        });
      } else if (cmd.mode === 'guided-choice') {
        Object.assign(assist, {
          selection_revision: 'chosen',
          needs_confirmation: false,
          lookup_status: 'need_model',
          guidance: { reply: '能看见具体型号吗？' },
        });
      } else if (cmd.mode === 'guided') {
        Object.assign(assist, {
          placement: 'different_surface',
          selection_revision: 'converted',
          lookup_status: null,
          plane: {
            reference_id: 'edge',
            measurement_line: obs.reference_options[0].measurement_line,
            original_mm: 120,
            equivalent_mm: 114,
            confirmed: false,
            geometry: { gap_mm: 20, camera_distance_mm: 400, direction: 'fruit_closer' },
          },
          guidance: { reply: '这个换算符合实际摆放吗？' },
        });
      } else if (cmd.mode === 'guided-plane') {
        assist.plane.confirmed = true;
        assist.selection_revision = 'ready';
      }
    }
    if (pathname === '/api/config')
      return route.fulfill({ json: { ...version, reference_assist_cloud: true } });
    if (pathname === scope + '/images/1.jpg')
      return route.fulfill({ response: await page.request.get(base.origin + '/media/citrus.webp') });
    if (pathname === scope || pathname === scope + '/reference-assist')
      return route.fulfill({
        json: {
          id,
          mode: 'real',
          status: 'need_reference',
          reference_policy: 'deepseek',
          observations: [obs],
        },
      });
    return route.continue();
  });
  const ui = (id) => page.locator('#' + id);
  await page.goto(base.origin + '/order.html#reference/' + id);
  await ui('drawReference').waitFor();
  assert.equal(writes.length, 0);
  assert.equal(await ui('confirmScale').isVisible(), false);
  const message = '这条边有些偏，请再核对一下。'.repeat(8);
  await ui('referenceChatInput').tap();
  await page.setViewportSize({ width: 390, height: 392 });
  await ui('referenceChatInput').fill(message);
  assert.ok(await ui('drawReference').isDisabled());
  await page.waitForFunction(() => document.querySelector('#referenceChatSend').getBoundingClientRect().bottom <= innerHeight);
  assert.equal(await ui('referenceChatInput').inputValue(), message);
  await ui('referenceChatInput').fill('');
  await page.setViewportSize({ width: 390, height: 844 });
  await ui('drawReference').tap();
  const box = await ui('pickCanvas').boundingBox();
  const tap = (x, y) => page.touchscreen.tap(box.x + x * box.width, box.y + y * box.height);
  await tap(0.2, 0.2);
  assert.equal(await ui('checkPick').isDisabled(), true);
  await tap(0.8, 0.3);
  // Older servers do not advertise coin shortcuts. Keep the generic workflow available.
  assert.equal(await page.locator('#linePicker #pickCoins button:visible').count(), 0);
  await ui('clearPick').tap();
  assert.equal(await ui('checkPick').isDisabled(), true);
  await tap(0.2, 0.2);
  await tap(0.8, 0.3);
  await ui('checkPick').tap();
  await ui('measurement').waitFor();
  assert.equal(writes.length, 1);
  assert.equal(writes[0].selection_revision, 'before');
  assert.equal(writes[0].capture_token, 'fresh');
  assert.ok(writes[0].cloud_consent && writes[0].draw_new);
  assert.equal(writes[0].mode, 'guided-confirm');
  assert.ok(Math.abs(writes[0].line[0][0] - 251) < 6 && Math.abs(writes[0].line[1][0] - 1003) < 6);
  assert.equal(await ui('confirmScale').isVisible(), false);
  await ui('findAnother').click();
  await page.waitForLoadState('networkidle');
  assert.ok(writes[1].find_another);
  assert.equal(writes[1].selection_revision, 'after');
  await ui('confirmEdge').tap();
  await page.waitForFunction(() => document.querySelector('#reply').textContent.includes('具体型号'));
  assert.equal(writes[2].mode, 'guided-choice');
  assert.match(await ui('referenceChatInput').getAttribute('placeholder'), /型号/);
  assert.equal(await ui('confirmScale').isVisible(), false);
  await ui('referenceChatInput').fill('实测12厘米，盒盖在下层');
  await ui('referenceChatSend').tap();
  await ui('confirmPlane').waitFor();
  assert.equal(writes[3].selection_revision, 'chosen');
  assert.equal(await ui('planeEquivalent').innerText(), '≈ 114 mm');
  assert.equal(await ui('confirmScale').isVisible(), false);
  await ui('confirmPlane').tap();
  await ui('confirmScale').waitFor();
  assert.equal(writes[4].mode, 'guided-plane');
  assert.equal(writes[4].selection_revision, 'converted');
  assert.equal(writes.length, 5);
  assert.equal(await ui('confirmScale').innerText(), '确认尺寸并估重');
  await ui('referenceChatInput').fill('等一下');
  assert.ok(await ui('confirmScale').isDisabled());
  await ui('referenceChatInput').fill('');
  assert.ok(await ui('confirmScale').isEnabled());
  assert.equal(await page.evaluate(() => document.body.scrollWidth <= window.innerWidth), true);
  assert.deepEqual(errors, []);
  await page.close();
  console.log(
    'PASS: read-only restore, touch editing, multi-turn chat, separate edge, plane and weight confirmation'
  );
}

async function manualCoinEstimate(browser, base) {
  const page = await browser.newPage({
    viewport: { width: 320, height: 680 }, isMobile: true, hasTouch: true, reducedMotion: 'reduce',
  });
  page.setDefaultTimeout(6500);
  const id = 'b'.repeat(32), scope = '/api/orders/' + id;
  const version = { reference_input_version: 'coin-v1', reference_vision_signature: 'fixture' };
  const coins = [
    { code: 'cny1_old', label: '旧版 1 元硬币', length_mm: 25 },
    { code: 'cny1_new', label: '新版 1 元硬币', length_mm: 22.25 },
    { code: 'cny5j', label: '5 角硬币', length_mm: 20.5 },
    { code: 'cny1j', label: '兰花 1 角硬币', length_mm: 19 },
  ];
  const obs = {
    ...version, stage: 'first', capture_token: 'current-photo', image_width: 1254, image_height: 1254,
    detected_instances: [{ instance_id: 'i1', label: 'apple', box: [450, 460, 820, 835] }],
    reference_options: [],
    reference_assist: {
      ...version, capture_token: 'current-photo', guided: true, selection_revision: 'before-coin',
      guidance: { id: 'before-coin', reply: '你想选哪件参照物？' },
    },
  };
  const order = {
    id, species: 'apple', mode: 'real', status: 'need_reference',
    reference_policy: 'deepseek', observations: [obs],
  };
  const writes = [], errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.route('**/*', async (route) => {
    const req = route.request(), { origin, pathname } = new URL(req.url());
    if (origin !== base.origin) return route.abort();
    if (req.method() === 'POST') {
      const cmd = req.postDataJSON();
      writes.push({ pathname, cmd });
      if (pathname === scope + '/reference-assist' && cmd.mode === 'guided-coin') {
        obs.reference_options = [{
          id: 'edited-coin', part_kind: 'edited_edge', label: coins[0].label, measurement_line: cmd.line,
        }];
        obs.reference_assist = {
          ...version, capture_token: obs.capture_token, guided: true, source: 'manual_coin',
          placement: 'same_surface', measured_length_mm: 25, reference_id: 'edited-coin',
          standard_code: coins[0].code, label: coins[0].label, selection_revision: cmd.request_id,
          guidance: { id: cmd.request_id, reference_id: 'edited-coin', reply: '已采用 25 毫米。' },
        };
        return route.fulfill({ json: order });
      }
      if (pathname === scope + '/reference' && obs.reference_options.length) {
        const reference = { ...version, ...obs.reference_options[0], length_mm: 25 };
        return route.fulfill({ json: {
          ...order, status: 'awaiting_choice', top_evidence: { reference },
          draft: { stage: 'first', reference, prediction_g: 168, instances: obs.detected_instances },
        } });
      }
      errors.push('Unexpected coin operation: ' + pathname);
      return route.abort();
    }
    if (pathname === '/api/config')
      return route.fulfill({ json: { ...version, reference_assist_cloud: true, manual_coins: coins } });
    if (pathname === scope + '/images/1.jpg')
      return route.fulfill({ response: await page.request.get(base.origin + '/media/citrus.webp') });
    if (pathname === scope) return route.fulfill({ json: order });
    return route.continue();
  });
  const ui = (id) => page.locator('#' + id);
  const buttons = page.locator('#linePicker #pickCoins button');
  const oldYuan = page.locator('#linePicker #pickCoins button[data-code="cny1_old"]');
  const cannotSubmit = async () => {
    assert.equal(await page.locator('#linePicker #pickCoins button:visible:enabled').count(), 0);
    assert.equal(writes.length, 0);
  };
  const tap = async (x, y) => {
    const box = await ui('pickCanvas').boundingBox();
    await page.touchscreen.tap(box.x + x * box.width, box.y + y * box.height);
  };
  await page.goto(base.origin + '/order.html#reference/' + id);
  await ui('drawReference').tap();
  await ui('pickCanvas').waitFor();
  await cannotSubmit();
  await tap(0.2, 0.3);
  await cannotSubmit();
  await tap(0.2, 0.3);
  await cannotSubmit();
  await ui('clearPick').tap();
  await tap(0.2, 0.3);
  await tap(0.3, 0.3);
  await oldYuan.waitFor();
  assert.deepEqual((await buttons.evaluateAll((nodes) => nodes.map((b) => b.dataset.code))).sort(),
    coins.map((c) => c.code).sort());
  for (const c of coins)
    assert.ok((await page.locator('#pickCoins [data-code="' + c.code + '"]').innerText()).includes(c.length_mm + ' mm'));
  assert.equal(await page.locator('#linePicker #pickCoins button:visible:enabled').count(), 4);
  for (const [width, height] of [[320, 568], [320, 680], [568, 320], [844, 390], [390, 844]]) {
    await page.setViewportSize({ width, height });
    await page.evaluate(() => new Promise(requestAnimationFrame));
    assert.ok(await ui('linePicker').evaluate((el) => el.scrollWidth <= el.clientWidth + 1),
      'coin shortcuts overflow the picker at ' + width);
    assert.ok(await ui('linePicker').evaluate((el) => el.scrollHeight <= el.clientHeight + 1),
      'coin confirmation clipped at ' + width);
    assert.ok(await buttons.evaluateAll((nodes) => nodes.every((el) => {
      const rect = el.getBoundingClientRect();
      return rect.left >= 0 && rect.right <= window.innerWidth && el.scrollWidth <= el.clientWidth + 1;
    })), 'coin size labels overflow their buttons at ' + width);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  }
  await ui('clearPick').tap();
  await cannotSubmit();
  // The first touch starts a potential line. A second finger must undo it
  // before zooming, and the eventual line still uses original photo pixels.
  const cdp = await page.context().newCDPSession(page);
  const initial = await ui('pickCanvas').boundingBox();
  const pinch = (type, offsets) => cdp.send('Input.dispatchTouchEvent', {
    type, touchPoints: offsets.map((x, id) => ({
      x: initial.x + initial.width * x, y: initial.y + initial.height / 2, id: id + 1,
    })),
  });
  await pinch('touchStart', [.35]);
  await page.locator('#linePicker .touch-lens').waitFor();
  await pinch('touchStart', [.35, .65]);
  await pinch('touchMove', [.2, .8]);
  await pinch('touchEnd', []);
  await ui('resetZoom').waitFor();
  assert.ok((await ui('pickCanvas').boundingBox()).width > initial.width * 1.85);
  await cannotSubmit();
  assert.equal(await page.locator('#linePicker .touch-lens').isVisible(), false);
  await tap(0.6, 0.4);
  await cannotSubmit();
  await tap(0.7, 0.4);
  await ui('resetZoom').tap();
  assert.ok(Math.abs((await ui('pickCanvas').boundingBox()).width - initial.width) < 1);
  await oldYuan.tap();
  // No additional chat reply, plane confirmation or estimate click is allowed.
  await ui('report').waitFor();
  assert.equal(await ui('total').innerText(), '168');
  assert.equal(await ui('linePicker').isVisible(), false);
  assert.deepEqual(writes.map((w) => w.pathname), [scope + '/reference-assist', scope + '/reference']);
  const [choice, estimate] = writes.map((w) => w.cmd);
  assert.ok(choice.request_id && estimate.request_id && choice.request_id !== estimate.request_id);
  assert.equal(choice.mode, 'guided-coin');
  assert.equal(choice.standard_code, 'cny1_old');
  assert.equal(choice.capture_token, 'current-photo');
  assert.equal(choice.selection_revision, 'before-coin');
  assert.equal('length_mm' in choice, false);
  for (const key of ['draw_new', 'same_plane', 'cloud_consent']) assert.equal(choice[key], true);
  assert.equal(choice.line.length, 2);
  for (const [i, x] of [0.6, 0.7].entries()) {
    assert.ok(Math.abs(choice.line[i][0] - 1254 * x) < 6);
    assert.ok(Math.abs(choice.line[i][1] - 1254 * 0.4) < 6);
  }
  assert.equal(estimate.capture_token, 'current-photo');
  assert.equal(estimate.reference_id, 'edited-coin');
  assert.equal(estimate.selection_revision, choice.request_id);
  assert.deepEqual(errors, []);
  await page.close();
  console.log('PASS: manual coin shortcuts, fresh diameter after reset, direct estimate on mobile');
}

async function main() {
  const base = new URL(process.argv[2]);
  assert.equal(base.hostname, '127.0.0.1');
  const browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || 'chrome',
    headless: true,
  });
  try {
    const page = await browser.newPage({ reducedMotion: 'reduce' });
    const calls = [],
      errors = [],
      saves = [];
    page.setDefaultTimeout(10000);
    page.on('pageerror', (e) => errors.push(e.message));
    await page.route('**/*', async (route) => {
      const req = route.request();
      const { origin, pathname } = new URL(req.url());
      if (origin !== base.origin) {
        errors.push('unexpected origin ' + origin);
        return route.abort();
      }
      if (pathname.startsWith('/api/')) calls.push(pathname);
      if (req.method() === 'POST') {
        const body = req.postDataJSON();
        if (
          (pathname === '/api/orders' && body.mode !== 'practice') ||
          (pathname.endsWith('/capture') && body.analysis !== 'manual') ||
          !/^\/api\/orders(?:\/[^/]+\/(?:capture|close))?$/.test(pathname)
        ) {
          errors.push('unexpected write ' + pathname);
          return route.abort();
        }
        if (pathname.endsWith('/close')) {
          saves.push(body.request_id);
          if (saves.length === 1) {
            // The API commits the write but its answer never reaches the browser.
            const response = await route.fetch();
            assert.ok(response.ok());
            return route.abort('connectionreset');
          }
        }
      }
      await route.continue();
    });
    const ui = (id) => page.locator('#' + id);
    await page.goto(base.href);
    await page.waitForLoadState('networkidle');
    for (const [width, height] of [
      [1440, 900],
      [1024, 768],
      [820, 1180],
      [768, 1024],
      [568, 320],
      [844, 390],
      [320, 568],
      [375, 667],
      [390, 844],
      [430, 932],
      [320, 680],
    ]) {
      await page.setViewportSize({ width, height });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
      const capture = await ui('takePhoto').boundingBox();
      assert.ok(capture.y + capture.height <= height, 'capture must be visible at ' + width);
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await ui('settings').click();
    await page.keyboard.press('Escape');
    await ui('openPractice').click();
    await ui('confirmScale').waitFor();
    await ui('markCanvas').focus();
    await page.keyboard.press('ArrowRight');
    await ui('undoLine').click();
    await ui('confirmScale').click();
    await ui('report').waitFor();
    assert.equal(await page.locator('#fruits summary').count(), 5);
    const total = await ui('total').innerText();
    assert.ok(Number(total) > 0);
    await page.locator('#fruits summary').first().click();
    await page.locator('#fruits canvas').first().waitFor();
    await ui('closeOrder').click();
    await ui('retry').waitFor();
    assert.equal(await page.evaluate(() => document.activeElement.id), 'retry');
    await ui('retry').click();
    await ui('saved').waitFor();
    assert.ok(saves[0]);
    assert.deepEqual(saves, [saves[0], saves[0]]);
    const historyRequests = calls.length;
    await ui('navHistory').click();
    await page.locator('.record').first().waitFor();
    assert.equal(calls[historyRequests], '/api/orders/summary');
    assert.ok(!calls.slice(historyRequests).includes('/api/orders'));
    await page.locator('.record').first().click();
    await ui('saved').waitFor();
    assert.equal(await ui('total').innerText(), total);
    assert.deepEqual(errors, []);
    console.log('PASS: responsive layout, practice, editing, mesh, lost response, retry and history');
    await recordsWorkflow(browser, base);
    await fruitSelectionRecovery(browser, base);
    await referenceRecovery(browser, base);
    await manualCoinEstimate(browser, base);
  } finally {
    await browser.close();
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
