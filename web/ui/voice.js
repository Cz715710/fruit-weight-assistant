import { icon } from './icons.js';

const $ = (id) => document.getElementById(id);
const read = (id) => $(id).textContent.trim();
const fallback = '此浏览器不支持语音输入，可用系统键盘听写。';
const speechError = '当前无法播报，请检查系统中文语音设置。';
let active;

const digits = '零一二三四五六七八九';
// Only normalize an explicit measurement, leaving model numbers and sentence punctuation alone.
const lengthToken =
  /([零一二两三四五六七八九十百]+|[\d０-９]{1,4})(?:([ 　]*[点.．。｡][ 　]*)([零一二三四五六七八九\d０-９]{1,3}))?[ 　]*(毫米|厘米|公分|[mMcCｍＭｃＣ][mMｍＭ](?![a-zA-Zａ-ｚＡ-Ｚ]))/u;
const fullLength = new RegExp('^' + lengthToken.source + '[。.]?$', 'u');
const inlineLength = new RegExp(
  /(?<![第号零一二两三四五六七八九十百千万点\d０-９.．a-zA-Zａ-ｚＡ-Ｚ])(?<![零一二两三四五六七八九十百\d０-９][至到～-])/u.source +
    lengthToken.source,
  'gu'
);

function wholeNumber(integer) {
  if (/^\d+$/.test(integer)) return integer;
  const match =
    /^(?:([一二三四五六七八九])百)?(?:([一二三四五六七八九]?)十|(零))?([一二三四五六七八九]?)$/.exec(
      integer.replace('两', '二')
    );
  if (!match) return null;
  const [, hundreds, tens, zero, ones] = match;
  // “一百二” and “一百零” are ambiguous or incomplete.
  if (
    (hundreds && (tens === '' || (ones && tens == null && !zero))) ||
    (zero && !(hundreds && ones) && integer !== '零')
  )
    return null;
  return (
    100 * digits.indexOf(hundreds || '零') +
    10 * (tens === '' ? 1 : digits.indexOf(tens || '零')) +
    digits.indexOf(ones || '零')
  );
}

export function spokenLength(text) {
  const parts = fullLength.exec(text);
  if (!parts) return text;
  const [, integer, separator, decimal, unit] = parts;
  const whole = wholeNumber(integer.normalize('NFKC'));
  if (whole == null) return text;
  // A separated list marker such as “1。 5厘米” is not a decimal.
  if (/^[1-9]$/.test(whole) && separator?.length > 1 && separator.trim() !== '点') return text;
  const fraction = decimal
    ? '.' + decimal.normalize('NFKC').replace(/[零一二三四五六七八九]/gu, (c) => digits.indexOf(c))
    : '';
  return whole + fraction + (unit === '公分' ? '厘米' : unit.normalize('NFKC').toLowerCase());
}

// A sentence can name an object, give several distances and ask for an estimate.
// Keep the wording (including ranges and negations) and only convert explicit units.
export function normalizeLengths(text) {
  // Repeated sentence-initial markers can also be a compact list (“1。5cm，2。40cm”).
  const markers = text.match(/(?:^|[，,、；;\n])[ 　]*[1-9１-９一二三四五六七八九][。｡]/gu);
  return text.replace(inlineLength, (match) =>
    markers?.length > 1 && /^[1-9１-９一二三四五六七八九][。｡]/u.test(match) ? match : spokenLength(match)
  );
}

function toggle(button, on) {
  const mic = button.id === 'dictate';
  const caption = on ? (mic ? '结束语音输入' : '停止播报') : button.dataset.idle;
  button.title = caption;
  button.setAttribute('aria-label', caption);
  button.setAttribute('aria-pressed', String(on));
  button.replaceChildren(icon(on ? 'stop' : mic ? 'mic' : 'speaker'));
}

function finish(session, message = '') {
  if (active !== session) return;
  active = null;
  clearTimeout(session.timer);
  toggle(session.button, false);
  session.status.textContent = message;
}

function release(session) {
  try {
    if (session.recognition) session.recognition.abort();
    else window.speechSynthesis.cancel();
  } catch {
    // A browser may already have closed its speech service during a page transition.
  }
}

export function stopVoice() {
  const session = active;
  if (session) {
    // Invalidate callbacks before cancelling. Some engines fire onend synchronously.
    finish(session);
    release(session);
  }
  $('voiceStatus').textContent = '';
  $('resultVoiceStatus').textContent = '';
}

function stopListening(session) {
  if (active !== session || session.stopping) return;
  session.stopping = true;
  session.status.textContent = '正在转成文字…';
  clearTimeout(session.timer);
  session.timer = setTimeout(() => {
    if (active !== session) return;
    finish(session, '没有收到识别结果，可用系统键盘听写。');
    release(session);
  }, 5000);
  try {
    session.recognition.stop();
  } catch {
    finish(session, '语音输入未完成，请重试。');
    release(session);
  }
}

function listen() {
  if (active?.recognition) return stopListening(active);
  stopVoice();
  const input = $('referenceChatInput'),
    status = $('voiceStatus');
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!window.isSecureContext) {
    status.textContent = '请用安全连接打开页面，或使用系统键盘听写。';
    return;
  }
  if (!Recognition) {
    status.textContent = fallback;
    return;
  }
  const session = { button: $('dictate'), status };
  active = session;
  try {
    const recognition = new Recognition();
    session.recognition = recognition;
    recognition.lang = 'zh-CN';
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.onstart = () => {
      if (active === session && !session.stopping) status.textContent = '正在听，点方块结束。';
    };
    recognition.onresult = (event) => {
      if (active !== session) return;
      const results = Array.from(event.results);
      if (results.some((r) => !r.isFinal)) return;
      const text = results
        .map((r) => r[0].transcript)
        .join('')
        .trim();
      if (!text) return;
      const next = input.value + normalizeLengths(text);
      if (next.length > input.maxLength) {
        finish(session, '文字较长，请缩短后再说。');
        release(session);
        return;
      }
      finish(session);
      release(session);
      input.value = next;
      // Same validation as keyboard edits. Only the shopper can send or confirm.
      input.dispatchEvent(new Event('input', { bubbles: true }));
    };
    recognition.onerror = ({ error }) => {
      const message = {
        'not-allowed': '麦克风未获授权，请允许访问或使用系统键盘听写。',
        'audio-capture': '麦克风不可用，请检查设备。',
        'no-speech': '没听清，点麦克风再试一次。',
        'service-not-allowed': fallback,
        'language-not-supported': '请使用支持中文听写的浏览器或系统键盘。',
        network: '语音服务连接失败，可用系统键盘听写。',
      }[error];
      finish(session, message || '语音输入未完成，请重试。');
    };
    recognition.onend = () => finish(session, '没听清，点麦克风再试一次。');
    toggle(session.button, true);
    status.textContent = '正在连接麦克风…';
    session.timer = setTimeout(() => stopListening(session), 25000);
    recognition.start();
  } catch {
    finish(session, '无法启动语音输入，可用系统键盘听写。');
    if (session.recognition) release(session);
  }
}

function speechText(result) {
  const phrases = [];
  if (result) {
    phrases.push(read('resultTitle'), '约' + read('total') + '克', read('summary'));
    if (read('resultNote')) phrases.push(read('resultNote'));
    if (read('price')) phrases.push(read('price').replace(/¥([\d.]+)/, '$1元'));
  } else {
    if (!$('measurement').hidden) phrases.push(read('referenceLabel') + read('referenceSize'));
    if (!$('planeReview').hidden) {
      phrases.push('原长' + read('planeOriginal'), '换算后' + read('planeEquivalent'));
    }
    phrases.push(read('reply'));
    if (read('scaleHint')) phrases.push(read('scaleHint'));
  }
  return phrases
    .join('。')
    .replace(/≈\s*/g, '约')
    .replace(/(\d)\s*mm\b/gi, '$1毫米')
    .replace(/ · /g, '，');
}

function speak(button) {
  const stopping = active?.button === button;
  stopVoice();
  if (stopping) return;
  const result = button.id === 'speakResult';
  const status = $(result ? 'resultVoiceStatus' : 'voiceStatus');
  const synth = window.speechSynthesis;
  if (!synth || !window.SpeechSynthesisUtterance) {
    status.textContent = speechError;
    return;
  }
  const session = { button, status };
  active = session;
  try {
    const utterance = new window.SpeechSynthesisUtterance(speechText(result));
    utterance.lang = 'zh-CN';
    const local = synth.getVoices().find((v) => v.localService && /^zh[-_](CN|Hans)/i.test(v.lang));
    if (local) utterance.voice = local;
    utterance.onend = () => finish(session);
    utterance.onerror = () => finish(session, speechError);
    toggle(button, true);
    session.timer = setTimeout(() => {
      if (active !== session) return;
      finish(session, speechError);
      release(session);
    }, 60000);
    synth.speak(utterance);
  } catch {
    finish(session, speechError);
  }
}

export function initVoice() {
  for (const id of ['dictate', 'speakReply', 'speakResult']) {
    const button = $(id);
    button.dataset.idle = button.title;
    button.onclick = id === 'dictate' ? listen : () => speak(button);
  }
  $('referenceChatInput').addEventListener('input', () => {
    if (active?.recognition) stopVoice();
    else $('voiceStatus').textContent = '';
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) stopVoice();
  });
  window.addEventListener('pagehide', stopVoice);
}
