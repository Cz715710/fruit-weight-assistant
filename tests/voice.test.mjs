import test from 'node:test';
import assert from 'node:assert/strict';
import { initVoice, normalizeLengths, spokenLength, stopVoice } from '../web/ui/voice.js';

class Node extends EventTarget {
  dataset = {};
  classList = { add() {} };
  textContent = '';
  value = '';
  maxLength = 240;
  constructor(id) {
    super();
    this.id = id;
    this.title = id;
  }
  setAttribute(name, value) {
    this[name] = value;
  }
  append() {}
  replaceChildren() {}
  click() {
    this.onclick();
  }
}

function setup(t) {
  const nodes = new Map();
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, new Node(id));
    return nodes.get(id);
  }
  const log = { recognitions: [], input: 0, submitted: 0, spoken: [], cancelled: 0 };
  class Recognition {
    constructor() {
      log.recognitions.push(this);
    }
    start() {
      this.onstart();
    }
    abort() {
      this.aborted = true;
      this.onend();
    }
    stop() {
      this.stopped = true;
    }
    result(transcript, isFinal = true) {
      this.onresult({ results: [Object.assign([{ transcript }], { isFinal })] });
    }
  }
  globalThis.document = Object.assign(new EventTarget(), {
    createElementNS: (_, tag) => new Node(tag),
    getElementById: get,
  });
  globalThis.window = Object.assign(new EventTarget(), {
    isSecureContext: true,
    webkitSpeechRecognition: Recognition,
    SpeechSynthesisUtterance: class {
      constructor(text) {
        this.text = text;
      }
    },
    speechSynthesis: {
      getVoices: () => [{ lang: 'zh-CN', localService: true }],
      speak: (item) => log.spoken.push(item),
      cancel: () => log.cancelled++,
    },
  });
  const input = get('referenceChatInput');
  input.addEventListener('input', () => log.input++);
  get('chatForm').addEventListener('submit', () => log.submitted++);
  get('planeReview').hidden = true;
  initVoice();
  t.after(() => {
    stopVoice();
    delete globalThis.window;
    delete globalThis.document;
  });
  return { get, log, input, mic: get('dictate'), status: get('voiceStatus') };
}

test('only convert unambiguous standalone lengths, preserving qualifiers and uncertainty', () => {
  for (const [a, b] of [
    ['一百六十五毫米', '165毫米'],
    ['十六点五厘米。', '16.5厘米'],
    ['两公分', '2厘米'],
    ['一百零二毫米', '102毫米'],
    ['二十五毫米', '25毫米'],
    ['零点五厘米', '0.5厘米'],
    ['22.25毫米', '22.25毫米'],
    ['15公分', '15厘米'],
  ])
    assert.equal(spokenLength(a), b);
  for (const text of [
    '一元硬币',
    '一百二毫米',
    '一厘米左右',
    '大概十五厘米',
    '十到十二厘米',
    '新款充电盒',
  ])
    assert.equal(spokenLength(text), text);
});

test('several spoken steps keep coin denominations, qualifiers and the action intact', () => {
  assert.equal(normalizeLengths('用一元硬币，直径二十五毫米，直接估重'), '用一元硬币，直径25毫米，直接估重');
  assert.equal(normalizeLengths('原长十六点五公分，垫高两厘米，镜头距四十厘米'),
    '原长16.5厘米，垫高2厘米，镜头距40厘米');
  assert.equal(normalizeLengths('大概十到十二厘米，先别估重'), '大概十到十二厘米，先别估重');
  assert.equal(normalizeLengths('一百二毫米'), '一百二毫米');
});

test('typed and dictated decimals normalize only within explicit length tokens', () => {
  for (const [text, expected] of [
    ['16。5cm', '16.5cm'],
    ['16。 5cm', '16.5cm'],
    ['16  。  5 cm', '16.5cm'],
    ['2 点 5厘米', '2.5厘米'],
    ['１６．５ ｃｍ', '16.5cm'],
    ['１６｡５ＣＭ', '16.5cm'],
    ['16点五公分', '16.5厘米'],
    ['十六点５厘米', '16.5厘米'],
    ['２２。２５ＭＭ', '22.25mm'],
    ['０。 ５毫米', '0.5毫米'],
    ['手机长１６。５cm，拍摄距离４０ＣＭ，高出两厘米。先别估重', '手机长16.5cm，拍摄距离40cm，高出2厘米。先别估重'],
    ['长3。5cm，宽2。5cm', '长3.5cm，宽2.5cm'],
  ]) {
    assert.equal(normalizeLengths(text), expected);
    assert.equal(normalizeLengths(expected), expected);
  }
  for (const text of [
    '第16。5cm',
    '编号3。5cm',
    '1。5cm，2。40cm',
    '1。 5厘米，2。 40厘米',
    '1. 5cm，2. 40cm',
    '16cm。5cm是高度差',
    '型号T１６。5cm',
    '16，5cm',
    '16、5cm',
    '16。5元',
    '16。5',
    '16。5cmx',
    '15到16。5cm',
  ]) assert.equal(normalizeLengths(text), text);
});

test('Chinese punctuation from the microphone is corrected before editing, never auto-sent', (t) => {
  const { mic, input, log } = setup(t);
  mic.click();
  log.recognitions[0].result('长１６。 ５厘米，镜头离手机４０ｃｍ。');
  assert.equal(input.value, '长16.5厘米，镜头离手机40cm。');
  assert.equal(log.input, 1);
  assert.equal(log.submitted, 0);
});

test('dictation appends a final editable draft, fires input once, never submits', (t) => {
  const { mic, status, input, log } = setup(t);
  input.value = '这条边';
  mic.click();
  const [recognition] = log.recognitions;
  assert.equal(recognition.lang, 'zh-CN');
  assert.equal(mic['aria-pressed'], 'true');
  recognition.result('一百', false);
  assert.equal(input.value, '这条边');
  mic.click();
  assert.ok(recognition.stopped);
  recognition.result('一百六十五毫米');
  recognition.result('迟到的文字');
  assert.equal(input.value, '这条边165毫米');
  assert.equal(log.input, 1);
  assert.equal(log.submitted, 0);
  assert.equal(mic['aria-pressed'], 'false');
  assert.equal(status.textContent, '');
});

test('permission errors, unsupported sessions and oversized input preserve the draft', (t) => {
  const { mic, status, input, log } = setup(t);
  input.value = '已有内容';
  mic.click();
  log.recognitions[0].onerror({ error: 'not-allowed' });
  log.recognitions[0].onend();
  assert.match(status.textContent, /授权/);
  input.maxLength = 5;
  mic.click();
  log.recognitions[1].result('很长的回复');
  assert.match(status.textContent, /较长/);
  window.isSecureContext = false;
  mic.click();
  assert.match(status.textContent, /安全连接/);
  window.isSecureContext = true;
  window.webkitSpeechRecognition = undefined;
  mic.click();
  assert.match(status.textContent, /键盘/);
  assert.equal(input.value, '已有内容');
  assert.equal(log.input, 0);
});

test('typing and changing page invalidate late speech results', (t) => {
  const { mic, input, log } = setup(t);
  mic.click();
  input.value = '手写';
  input.dispatchEvent(new Event('input'));
  assert.ok(log.recognitions[0].aborted);
  mic.click();
  log.recognitions[0].result('之前的话');
  assert.equal(mic['aria-pressed'], 'true');
  window.dispatchEvent(new Event('pagehide'));
  log.recognitions[1].result('后台返回的文字');
  assert.equal(input.value, '手写');
  assert.ok(log.recognitions[1].aborted);
});

test('reply and result playback are separate, can be stopped, and never read the draft', (t) => {
  const { get, log, input, mic } = setup(t);
  const reply = get('speakReply'),
    result = get('speakResult');
  input.value = '不要读草稿';
  get('reply').textContent = '请确认标线。';
  get('referenceLabel').textContent = '硬币直径';
  get('referenceSize').textContent = '22.25 mm';
  get('resultTitle').textContent = '整单估重';
  get('summary').textContent = '柑橘 · 5 颗';
  get('total').textContent = '117.3';
  get('price').textContent = '预计金额 ¥4.20';
  mic.click();
  reply.click();
  assert.ok(log.recognitions[0].aborted);
  assert.equal(log.spoken[0].text, '硬币直径22.25毫米。请确认标线。');
  assert.equal(log.spoken[0].lang, 'zh-CN');
  assert.ok(log.spoken[0].voice.localService);
  reply.click();
  assert.equal(log.cancelled, 1);
  get('planeReview').hidden = false;
  get('planeOriginal').textContent = '165 mm';
  get('planeEquivalent').textContent = '≈ 156.8 mm';
  reply.click();
  assert.match(log.spoken[1].text, /原长165毫米。换算后约156.8毫米/);
  result.click();
  log.spoken[1].onend();
  assert.equal(result['aria-pressed'], 'true');
  assert.equal(log.spoken[2].text, '整单估重。约117.3克。柑橘，5 颗。预计金额 4.20元');
  log.spoken[2].onend();
  assert.equal(result['aria-pressed'], 'false');
  get('resultNote').textContent = '本次估重可能有偏差，建议用秤复核。';
  result.click();
  assert.equal(log.spoken[3].text.match(/建议用秤复核/g)?.length, 1);
  log.spoken[3].onerror();
  assert.match(get('resultVoiceStatus').textContent, /无法播报/);
  window.speechSynthesis = undefined;
  reply.click();
  assert.match(get('voiceStatus').textContent, /无法播报/);
});
