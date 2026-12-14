import test from 'node:test';
import assert from 'node:assert/strict';
import { createNavigation } from '../web/ui/navigation.js';

const ref = '#reference/' + 'a'.repeat(32), result = '#order/' + 'a'.repeat(32);
function rig(hash = '') {
  const location = new URL('https://example.invalid/order.html?test=1' + hash);
  const entries = [{}], reads = [], queued = [];
  let onpop, cursor = 0;
  const history = {
    get state() { return entries[cursor].state; },
    replaceState(state, _, href) {
      location.href = new URL(href, location).href;
      entries[cursor] = { state, href: location.href };
    },
    pushState(...args) {
      entries.length = ++cursor;
      this.replaceState(...args);
    },
    go(delta) { queued.push(delta); },
  };
  const win = {
    history, location, scrollY: 0,
    addEventListener(_, fn) { onpop = fn; },
    document: { querySelector: () => win.dialog },
    scrollTo({ top }) { win.scrollY = top; },
  };
  const nav = createNavigation({
    blocked: () => win.blocked,
    reopen() {
      reads.push(nav.hash);
      if (!win.offline) nav.sync(win.canonical ?? nav.hash);
    },
  }, win);
  async function move(delta = queued.shift()) {
    cursor += delta;
    location.href = entries[cursor].href;
    await onpop();
  }
  return { entries, reads, win, move, nav, location, queued };
}

test('Back restores filters and scroll, Forward reloads by ID, same record revisions replace', async () => {
  const { entries, reads, win, move, nav, location } = rig();
  nav.sync('#history');
  const filters = { filter: 'real', query: '私有记录', status: 'pending' };
  win.scrollY = 430;
  nav.remember(filters);
  nav.sync(ref);
  nav.sync(ref);
  nav.sync(result);
  assert.equal(entries.length, 3);
  assert.ok(!JSON.stringify(entries).includes(filters.query));
  win.scrollY = 0;
  await move(-1);
  assert.deepEqual(nav.filters, filters);
  assert.equal(win.scrollY, 430);
  await move(-1);
  await move(1);
  await move(1);
  assert.equal(location.search, '?test=1');
  assert.deepEqual(reads, ['#history', '', '#history', result]);
});

test('in-app return to list never pushes another detail-list pair or reads twice', async () => {
  const { entries, reads, nav, move, location } = rig();
  nav.sync('#history');
  nav.sync(result);
  nav.sync('#history');
  await move();
  assert.equal(location.hash, '#history');
  assert.equal(entries.length, 3);
  assert.deepEqual(reads, []);
  await move(-1);
  assert.equal(location.hash, '');
});

test('modal and pending writes cancel Back; completion during rollback updates the correct record', async () => {
  const { win, nav, move, location, reads } = rig('#history');
  nav.sync(ref);
  win.dialog = { close: () => win.dialog = null };
  await move(-1);
  await move();
  assert.equal(win.dialog, null);
  assert.equal(location.hash, ref);
  win.blocked = true;
  await move(-1);
  assert.equal(nav.hash, ref);
  win.blocked = false;
  nav.sync(result);
  await move();
  assert.equal(location.hash, result);
  assert.deepEqual(reads, []);
  await move(-1);
  assert.equal(location.hash, '#history');
});

test('failed read keeps retry URL, later server status change replaces stale reference URL', async () => {
  const { win, nav, move, location, entries } = rig('#history');
  nav.sync(ref);
  win.offline = true;
  await move(-1);
  assert.equal(location.hash, '#history');
  assert.equal(nav.hash, '#history');
  win.offline = false;
  nav.sync('#history');
  win.canonical = result;
  await move(1);
  assert.equal(location.hash, result);
  assert.equal(entries.length, 2);
});

test('a new detail reached from the same list replaces the old forward branch', async () => {
  const { nav, reads, move, entries } = rig('#history');
  nav.sync(result);
  await move(-1);
  const other = '#order/' + 'b'.repeat(32);
  nav.sync(other);
  await move(-1);
  await move(1);
  assert.deepEqual(reads, ['#history', '#history', other]);
  assert.equal(entries.length, 2);
});
