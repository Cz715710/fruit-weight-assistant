import { $ } from './views.js';

export function settings() {
  const form = $('optionsForm'),
    fields = form.elements;
  const state = {
    name: '',
    price: '',
    species: 'auto',
    density: '',
    expanded: false,
    scene: false,
    consent: true,
  };
  try {
    state.consent = localStorage.getItem('fruit-reference-cloud') !== 'no';
  } catch {}
  let config = {};
  function cultivars() {
    const select = fields.density,
      old = select.value;
    fields.expanded.parentElement.hidden = fields.species.value !== 'auto';
    select.replaceChildren(new Option('按种类自动选择', ''));
    for (const o of config.density_catalog?.choices || []) {
      if (o.species !== 'strawberry' && o.cultivar && o.id &&
          (fields.species.value === 'auto' || fields.species.value === o.species))
        select.add(new Option(o.cultivar, o.id));
    }
    if (Array.from(select.options).some((o) => o.value === old)) select.value = old;
    select.parentElement.hidden = select.options.length <= 1;
  }
  function sync(c = config) {
    config = c;
    $('sceneOption').hidden = !c.cloud_scene_vision || !!c.mass_pair?.available;
    $('cloudOption').hidden = !c.reference_assist_cloud;
    $('cloudNote').hidden = !c.reference_assist_cloud || !state.consent;
  }
  function remember() {
    try {
      localStorage.setItem('fruit-reference-cloud', state.consent ? 'yes' : 'no');
    } catch {}
    sync();
  }
  $('settings').onclick = () => {
    fields.species.value = state.species;
    cultivars();
    for (const k of ['price', 'density', 'name']) fields.namedItem(k).value = state[k];
    for (const k of ['consent', 'expanded', 'scene']) fields.namedItem(k).checked = state[k];
    $('options').showModal();
  };
  fields.species.onchange = cultivars;
  form.onsubmit = (e) => {
    e.preventDefault();
    for (const k of ['price', 'species', 'density', 'name']) state[k] = fields.namedItem(k).value.trim();
    for (const k of ['consent', 'expanded', 'scene']) state[k] = fields.namedItem(k).checked;
    remember();
    $('options').close();
  };
  return {
    state,
    sync,
    allow() {
      state.consent = true;
      remember();
    },
    reset() {
      Object.assign(state, {
        name: '',
        density: '',
        expanded: false,
        scene: false,
        species: 'auto',
        price: '',
      });
    },
  };
}
