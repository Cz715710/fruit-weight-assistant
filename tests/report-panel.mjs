
export function panel(t) {
  const previous = globalThis.document;
  t.after(() => {
    if (previous === undefined) delete globalThis.document;
    else globalThis.document = previous;
  });
  const nodes = new Map();
  function create() {
    return {
      children: [], textContent: '', parentElement: {}, classList: { toggle() {} },
      get childElementCount() { return this.children.length; },
      append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children = items; },
      querySelector: get,
    };
  }
  function get(name) {
    if (!nodes.has(name)) nodes.set(name, create());
    return nodes.get(name);
  }
  globalThis.document = { body: { dataset: {} }, getElementById: get, createElement: create };
  return get;
}

export const content = (node) => [node.textContent, ...node.children.map(content)].join(' ');
