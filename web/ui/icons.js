// One local 24px stroke set. No remote fonts, widgets or trackers.
const shapes = {
  search: 'M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 1 1 13 0ZM15.4 15.4 21 21',
  draw: 'M4 16.5 16.8 3.7a2 2 0 0 1 2.8 0l.7.7a2 2 0 0 1 0 2.8L7.5 20 3 21l1-4.5ZM14.5 6l3.5 3.5M12 21h9',
  history: 'M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v6l3 2',
  book: 'M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14',
  settings:
    'M4 7h4m5 0h7M4 17h7m5 0h4M8 7a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0m3 10a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0',
  camera:
    'M3 8a2 2 0 0 1 2-2h2l1.5-2.5h7L17 6h2a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2ZM8 13a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
  image:
    'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2ZM3 17l5-5 4 4 5-6 4 4M8 8a1 1 0 1 0 2 0 1 1 0 1 0-2 0',
  play: 'M7 4l13 8-13 8Z',
  arrow: 'M4 12h16m-7-7 7 7-7 7',
  send: 'M5 11l7-7 7 7m-7-7v16',
  mic: 'M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0ZM5 10v1a7 7 0 0 0 14 0v-1m-7 8v4m-3 0h6',
  speaker: 'M3 9h4l5-4v14l-5-4H3ZM16 9a4.4 4.4 0 0 1 0 6m3-9a8.6 8.6 0 0 1 0 12',
  stop: 'M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Z',
  shield: 'M12 2 4 5v6q0 7 8 11 8-4 8-11V5ZM8.5 12l2.5 2.5 5-5',
  focus:
    'M8 3H5Q3 3 3 5v3m13-5h3q2 0 2 2v3M3 16v3q0 2 2 2h3m8 0h3q2 0 2-2v-3M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
  eye: 'M1.5 12Q12-3 22.5 12 12 27 1.5 12ZM9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
  plus: 'M5 12h14M12 5v14',
  x: 'M6 6l12 12M18 6 6 18',
  check: 'M4 13l5 5L20 6',
  save: 'M6 4q0-1 1-1h10q1 0 1 1v17l-6-4-6 4Z',
  ruler: 'm2 15 13-13 7 7-13 13Zm4-4 3 3m1-7 2 2m2-6 3 3',
  chat: 'M6 4h12q3 0 3 3v8q0 3-3 3h-8l-6 3v-4q-1 0-1-2V7q0-3 3-3ZM8 9h8m-8 4h5',
  refresh: 'M21 10a9 9 0 1 0-2 8m2-14v6h-6',
  next: 'm9 6 6 6-6 6',
};
export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg',
    svg = document.createElementNS(ns, 'svg'),
    path = document.createElementNS(ns, 'path');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.classList.add('icon');
  path.setAttribute('d', shapes[name]);
  if (name === 'play') path.setAttribute('fill', 'currentColor');
  svg.append(path);
  return svg;
}
export function mountIcons() {
  document.querySelectorAll('[data-icon]').forEach((el) => el.replaceWith(icon(el.dataset.icon)));
}
