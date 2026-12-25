// The rig page: sends simulated crowds at the filter and shows what it held.
const $ = (sel, root = document) => root.querySelector(sel);
const fmt = new Intl.NumberFormat('en-MY');

const headers = { 'Content-Type': 'application/json' };

async function api(path, body) {
  const res = await fetch(path, body === undefined ? { headers } : { method: 'POST', headers, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || 'The count desk did not answer. Try again in a moment.');
  return data;
}

let state = null;

function say(el, text, bad = false) {
  el.textContent = text;
  el.classList.toggle('bad', bad);
}

function ago(s) {
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

function showTarget() {
  const e = state.entries.find(x => x.id === $('#cheat-entry').value);
  $('#target').textContent = `${e.name} now has ${fmt.format(e.votes)} counted and ${fmt.format(e.frozen)} held.`;
}

function render() {
  const s = state;
  $('#held-n').textContent = fmt.format(s.totals.frozen);
  const why = $('#held-why');
  why.replaceChildren(...(s.held_reasons.length ? s.held_reasons.map(([text, n]) => {
    const li = document.createElement('li');
    li.innerHTML = `<span></span><b>${fmt.format(n)}</b>`;
    li.firstChild.textContent = text;
    return li;
  }) : [Object.assign(document.createElement('li'), { className: 'empty', textContent: 'Nothing held. Send a crowd to see the filter work.' })]));

  const sel = $('#cheat-entry');
  if (!sel.options.length) {
    [...s.entries].sort((x, y) => x.name.localeCompare(y.name)).forEach(e => sel.add(new Option(e.name, e.id)));
    sel.value = s.entries[2].id;
  }
  showTarget();

  const wire = $('#wire');
  const label = { counted: 'Counted', released: 'Released', frozen: 'Held', rejected: 'Rejected', declined: 'Declined' };
  wire.replaceChildren(...(s.log.length ? s.log.map(x => {
    const li = document.createElement('li');
    li.className = x.status === 'frozen' ? 'held' : x.status;
    const what = x.kind === 'paid' ? `pack of ${x.pack}` : 'free vote';
    li.innerHTML = `<span class="tag"></span> · <span class="what"></span><time></time><span class="why"></span>`;
    $('.tag', li).textContent = label[x.status] || x.status;
    $('.what', li).textContent = `${what} for ${x.entry_name}`;
    $('time', li).textContent = `, ${ago(x.ago_s)}`;
    $('.why', li).textContent = x.reasons[0] || '';
    return li;
  }) : [Object.assign(document.createElement('li'), { className: 'empty', textContent: 'No crowds yet. Send one and its votes appear here.' })]));
}

async function refresh() {
  try { state = await api('/api/rig'); render(); }
  catch (e) { if (!state) say($('#cheat-out'), e.message, true); }
}

$('#cheat-entry').addEventListener('change', () => { if (state) showTarget(); });
document.querySelectorAll('[data-crowd]').forEach(btn => btn.addEventListener('click', async () => {
  const out = $('#cheat-out');
  const all = document.querySelectorAll('[data-crowd]');
  all.forEach(b => b.disabled = true);
  say(out, 'The crowd is voting…');
  try {
    const r = await api('/api/rig/run', { kind: btn.dataset.crowd, entry: $('#cheat-entry').value });
    const parts = [`${fmt.format(r.frozen)} held`, `${fmt.format(r.counted)} counted`];
    if (r.declined) parts.push(`${fmt.format(r.declined)} declined at the card`);
    say(out, `${fmt.format(r.events)} votes arrived: ${parts.join(', ')}.`, r.kind === 'rally' ? r.frozen > r.counted : r.counted > 0);
  } catch (e) { say(out, e.message, true); }
  all.forEach(b => b.disabled = false);
  refresh();
}));
$('#cheat-reset').addEventListener('click', async () => {
  try { await api('/api/rig/reset', {}); say($('#cheat-out'), 'Crowds cleared. The practice count is back where it began.'); }
  catch (e) { say($('#cheat-out'), e.message, true); }
  refresh();
});

refresh();
setInterval(refresh, 5000);
