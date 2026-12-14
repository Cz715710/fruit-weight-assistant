const record = (hash) => /^#(?:reference|order)\/([a-f0-9]{32})$/.exec(hash)?.[1];

// Store only the page number in browser history. Searches live in this tab's memory.
export function createNavigation({ blocked, reopen }, win = window) {
  const { history, location } = win;
  const index = () => history.state?.weighPage;
  const url = (hash) => location.pathname + location.search + hash;
  let page = { index: index() ?? 0, hash: location.hash };
  const pages = new Map([[page.index, page]]);
  let opening = null, deferred = null;
  if (index() == null) history.replaceState({ ...history.state, weighPage: 0 }, '', location.href);
  history.scrollRestoration = 'manual';

  function write(hash, push) {
    const i = page.index + Number(push);
    history[push ? 'pushState' : 'replaceState']({ ...history.state, weighPage: i }, '', url(hash));
    page = { index: i, hash };
    pages.set(i, page);
  }

  function sync(hash) {
    // A write can finish between an accidental Back and its compensating Forward.
    if (index() !== (opening || page).index) {
      deferred = hash;
      return;
    }
    if (opening) {
      page = opening;
      opening = null;
      pages.set(page.index, page);
      if (page.hash !== hash) write(hash, false);
      else if (page.top) win.scrollTo({ top: page.top, behavior: 'instant' });
      return;
    }
    if (page.hash === hash) return;
    // Returning via the app's own list/home buttons should not create A → B → A.
    if (hash === '' || hash === '#history') {
      let i = page.index - 1;
      while (hash === '' && pages.get(i)?.hash) i--;
      if (pages.get(i)?.hash === hash) {
        const delta = i - page.index;
        page = pages.get(i);
        history.go(delta);
        return;
      }
    }
    const id = record(hash);
    write(hash, id ? id !== record(page.hash) : hash === '#history' && !page.hash);
  }

  win.addEventListener('popstate', async () => {
    const current = opening || page;
    if (index() === current.index && location.hash === current.hash) {
      if (deferred !== null) {
        const hash = deferred;
        deferred = null;
        sync(hash);
      }
      return;
    }
    const dialog = win.document.querySelector('dialog[open]');
    if (dialog || opening || blocked()) {
      dialog?.close();
      if (index() != null && index() !== current.index) history.go(current.index - index());
      else history.replaceState({ weighPage: current.index }, '', url(current.hash));
      return;
    }
    // A pasted fragment can create a same-document entry outside our stack.
    if (index() == null) history.replaceState({ weighPage: page.index + 1 }, '', location.href);
    const cached = pages.get(index());
    opening = cached?.hash === location.hash ? cached : { index: index(), hash: location.hash };
    try {
      await reopen();
    } finally {
      // A failed read keeps the requested URL for the existing read-only Retry.
      if (opening) {
        page = opening;
        opening = null;
        pages.set(page.index, page);
      }
    }
  });
  return {
    sync,
    get hash() { return (opening || page).hash; },
    remember(filters) {
      if (page.hash === '#history') Object.assign(page, { filters, top: win.scrollY });
    },
    get filters() { return (opening || page).filters; },
  };
}
