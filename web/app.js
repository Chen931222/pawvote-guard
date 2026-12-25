// The PawVote Count: front page. Polls the count, casts votes, runs sandbox checkout.
const $ = (sel, root = document) => root.querySelector(sel);
const fmt = new Intl.NumberFormat('en-MY');
const money = new Intl.NumberFormat('en-MY', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

// Who is voting, and how long the page was open, is decided by the server's own cookies.
const headers = { 'Content-Type': 'application/json' };

async function api(path, body) {
  const res = await fetch(path, body === undefined ? { headers } : { method: 'POST', headers, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || 'The count desk did not answer. Try again in a moment.');
  return data;
}

let state = null;
let openEntry = null;      // entry whose checkout form is open
let deadline = 0;          // ms timestamp when the count closes
const rows = new Map();

function say(el, text, bad = false) {
  el.textContent = text;
  el.classList.toggle('bad', bad);
}

function makeRow(entry) {
  const li = $('#row').content.firstElementChild.cloneNode(true);
  li.dataset.id = entry.id;
  $('.plate', li).src = entry.thumb;
  $('.plate', li).alt = entry.photo_alt;
  $('.story', li).textContent = entry.story;
  $('h2', li).textContent = entry.name;
  $('.about', li).textContent = `${entry.about} · entered by ${entry.owner}`;
  $('.cause', li).textContent = `For ${entry.shelter}`;
  const voteBtn = $('.vote', li), addBtn = $('.add', li), form = $('.checkout', li);
  voteBtn.setAttribute('aria-label', `Vote for ${entry.name}`);
  addBtn.setAttribute('aria-label', `Add votes for ${entry.name}`);
  $('.share', li).setAttribute('aria-label', `Share a link to ${entry.name}`);
  $('.share', li).addEventListener('click', () => share(entry));
  $('legend', form).textContent = `Add votes for ${entry.name}`;
  const packs = $('.packs', form);
  state.pricing.packs.forEach((n, i) => {
    const label = document.createElement('label');
    label.innerHTML = `<input type="radio" name="pack" value="${n}" ${i === 1 ? 'checked' : ''}><b>${n}</b><span>RM ${money.format(n * state.pricing.price_per_vote)}</span>`;
    packs.append(label);
  });

  form.addEventListener('change', () => showReach(li, entry));

  voteBtn.addEventListener('click', async () => {
    if (voteBtn.getAttribute('aria-disabled') === 'true') return;
    try {
      const r = await api('/api/vote', { entry: entry.id });
      say($('#notice'), r.status === 'counted'
        ? `Your vote for ${entry.name} is counted. The sponsor adds RM ${money.format(state.pricing.match_per_free_vote)} to ${entry.shelter}.`
        : `Your vote for ${entry.name} is held for a quick check: ${r.reasons[0] || 'unusual pattern'}. It will count once a reviewer clears it.`,
        r.status !== 'counted');
    } catch (e) { say($('#notice'), e.message, true); }
    refresh();
  });
  addBtn.addEventListener('click', () => {
    if (addBtn.getAttribute('aria-disabled') === 'true') return;
    openEntry = openEntry === entry.id ? null : entry.id;
    render();
    if (openEntry) $('input[name="card"]', form).focus();
  });
  $('.cancel', form).addEventListener('click', () => { openEntry = null; render(); addBtn.focus(); });
  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const pay = $('button[type="submit"]', form);
    pay.disabled = true; pay.textContent = 'Paying…';
    try {
      const pack = Number(new FormData(form).get('pack'));
      const r = await api('/api/checkout', { entry: entry.id, pack, card_number: form.card.value });
      if (r.status === 'counted') say($('#notice'), `${pack} votes added for ${entry.name}. RM ${money.format(r.amount)} paid in sandbox, for ${entry.shelter}.`);
      else if (r.status === 'declined') say($('#notice'), 'The card was declined, so no votes were added. Try the other test card.', true);
      else say($('#notice'), `Payment went through, and the ${pack} votes are held for a quick check: ${r.reasons[0] || 'unusual pattern'}.`, true);
      openEntry = null;
    } catch (e) { say($('#notice'), e.message, true); }
    pay.disabled = false; pay.textContent = 'Pay in sandbox';
    refresh();
  });
  return li;
}

// Friends are who votes, so a link that lands on one pet matters more than anything else here.
async function share(entry) {
  const url = `${location.origin}${location.pathname}?pet=${entry.id}`;
  if (navigator.share && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ title: `Vote for ${entry.name}`, text: `Vote for ${entry.name}. It raises money for ${entry.shelter}.`, url }); return; }
    catch (e) { if (e.name === 'AbortError') return; }
  }
  try { await navigator.clipboard.writeText(url); say($('#notice'), `Link to ${entry.name} copied. Send it to your friends.`); }
  catch { say($('#notice'), `Copy this link: ${url}`); }
}

// Somebody who followed a shared link should land on that pet.
function landOnShared() {
  const id = new URLSearchParams(location.search).get('pet');
  const li = id && rows.get(id);
  if (id && !li) {
    say($('#notice'), 'That pet is no longer in this contest. You can still vote for another one.', true);
    $('#notice').scrollIntoView({ block: 'start' });
  }
  if (!li) return;
  li.classList.add('shared');
  li.scrollIntoView({ block: 'center' });
  $('.vote', li).focus({ preventScroll: true });
}

function renderMine() {
  const mine = state.me && state.me.entry;
  const entered = mine && ['pending', 'approved'].includes(mine.status);
  $('#mine').hidden = !mine;
  $('#call').hidden = !!entered;
  if (!mine) return;
  const place = state.entries.findIndex(e => e.id === mine.id) + 1;
  $('#mine-img').hidden = !entered;
  if (!entered) sure(false);
  $('#mine-acts').hidden = !entered || !$('#mine-sure').hidden;
  $('#mine-share').hidden = mine.status !== 'approved';
  if (entered && $('#mine-img').dataset.id !== mine.id) {
    $('#mine-img').dataset.id = mine.id;
    $('#mine-img').src = mine.thumb;
    $('#mine-img').alt = mine.photo_alt;
  }
  $('#mine-h').textContent = { pending: `${mine.name} is waiting for a photo check`, approved: `${mine.name} is number ${place}`, rejected: `${mine.name}'s photo was not accepted`, removed: `${mine.name} was taken out of the contest` }[mine.status];
  $('#mine-text').textContent = {
    pending: 'Only you can see the photo until a person has looked at it. Voting opens once it is approved.',
    approved: `Votes for ${mine.name} raise money for ${mine.shelter}. Send the link to your friends and family.`,
    rejected: 'The photo has been deleted. You can enter again with a different one.',
    removed: `The people running the contest took the entry down and deleted the photo. What ${mine.name} raised still goes to ${mine.shelter}. You can enter again with a different photo.`,
  }[mine.status];
}

// Withdrawing cannot be undone, so it asks once, in place.
function sure(open) {
  $('#mine-sure').hidden = !open;
  $('#mine-acts').hidden = open;
}

// What is left for the shelter once the card company has taken its share.
function showReach(li, entry) {
  const p = state.pricing;
  const gross = Number($('input[name="pack"]:checked', li)?.value || 0) * p.price_per_vote;
  $('.reach', li).textContent = `About RM ${money.format(gross - gross * p.fee_rate - p.fee_fixed)} of RM ${money.format(gross)} reaches ${entry.shelter} after an estimated card fee.`;
}

function render() {
  const s = state;
  const list = $('#tally');
  for (const [id, li] of rows) {   // a pet that left while this page was open
    if (s.entries.some(e => e.id === id)) continue;
    li.remove(); rows.delete(id);
    if (openEntry === id) openEntry = null;
  }
  const top = Math.max(1, ...s.entries.map(e => e.votes));
  s.entries.forEach((e, i) => {
    let li = rows.get(e.id);
    if (!li) { li = makeRow(e); rows.set(e.id, li); }
    if (list.children[i] !== li) list.insertBefore(li, list.children[i] || null);
    $('.rank', li).textContent = i + 1;
    $('.votes', li).textContent = fmt.format(e.votes);
    $('.heldfig', li).textContent = e.frozen ? `+${fmt.format(e.frozen)} held` : '';
    const counted = (e.votes / top) * 72;
    $('.counted', li).style.width = `${counted}%`;
    $('.heldbar', li).style.width = `${Math.min(28, (e.frozen / top) * 72)}%`;
    const voteBtn = $('.vote', li);
    const used = !!(s.me && s.me.free_vote_used);
    voteBtn.setAttribute('aria-disabled', used ? 'true' : 'false');
    voteBtn.textContent = used ? 'Voted today' : 'Vote';
    const left = s.me ? s.me.paid_left : s.pricing.person_cap;
    const canBuy = left >= Math.min(...s.pricing.packs);
    if (!canBuy && openEntry === e.id) openEntry = null;
    $('.add', li).setAttribute('aria-disabled', canBuy ? 'false' : 'true');
    $('.add', li).textContent = canBuy ? 'Add votes' : 'Limit reached';
    const radios = [...li.querySelectorAll('input[name="pack"]')];
    radios.forEach(r => { r.disabled = Number(r.value) > left; });
    const open = radios.filter(r => !r.disabled);
    if (open.length && !open.some(r => r.checked)) open.at(-1).checked = true;
    $('.left', li).textContent = `You can buy ${fmt.format(left)} more ${left === 1 ? 'vote' : 'votes'}.`;
    showReach(li, e);
    $('.checkout', li).hidden = openEntry !== e.id;
    $('.add', li).setAttribute('aria-expanded', openEntry === e.id ? 'true' : 'false');
  });

  renderMine();

  const [a, b] = s.entries;
  const gap = a.votes - b.votes;
  $('#headline').textContent = gap === 0 ? `${a.name} and ${b.name} are level` : `${a.name} leads by ${fmt.format(gap)}`;
  const front = $('#front-img');
  if (front.dataset.id !== a.id) {
    front.dataset.id = a.id;
    front.src = a.photo;
    front.alt = a.photo_alt;
    $('#front-story').textContent = `${a.story} Entered by ${a.owner}. Votes for ${a.name} raise money for ${a.shelter}.`;
    $('#front-note').textContent = a.sample ? 'Sample entry: the photo is illustrative, and the owner, story and shelter are invented.' : 'Photo sent in by the owner. The shelter is invented for this demo.';
    $('#front').hidden = false;
  }
  const held = s.totals.frozen;
  $('#deck').innerHTML = `${fmt.format(s.totals.votes)} votes counted across ${s.entries.length} pets.` +
    (held ? ` <b>${fmt.format(held)} more are held for review</b> and count for nothing until a person clears them.` : ' No votes are being held right now.');

  $('#held-n').textContent = fmt.format(held);
  $('#held-why').hidden = !held;
  $('#held-why').replaceChildren(...s.held_reasons.map(([text, n]) => {
    const li = document.createElement('li');
    li.append(Object.assign(document.createElement('span'), { textContent: text }), Object.assign(document.createElement('b'), { textContent: fmt.format(n) }));
    return li;
  }));

  $('#money-match').textContent = money.format(s.totals.raised_match);
  $('#money-packs').textContent = money.format(s.totals.raised_packs);
  $('#money-total').textContent = money.format(s.totals.raised_match + s.totals.raised_packs);
  $('#money-shelters').replaceChildren(...s.totals.by_shelter.map(([name, rm]) => {
    const div = document.createElement('div');
    div.append(Object.assign(document.createElement('dt'), { textContent: name }), Object.assign(document.createElement('dd'), { textContent: `RM ${money.format(rm)}` }));
    return div;
  }));
  document.querySelectorAll('[data-match]').forEach(n => n.textContent = money.format(s.pricing.match_per_free_vote));
  document.querySelectorAll('[data-price]').forEach(n => n.textContent = money.format(s.pricing.price_per_vote));
  document.querySelectorAll('[data-cap]').forEach(n => n.textContent = fmt.format(s.pricing.person_cap));
  $('#dl-day').textContent = `Day ${s.contest.day} of ${s.contest.days}`;
}

function tick() {
  const left = Math.max(0, Math.round((deadline - Date.now()) / 1000));
  const h = Math.floor(left / 3600), m = Math.floor((left % 3600) / 60), sec = left % 60;
  $('#dl-clock').textContent = left ? `The count closes in ${h}h ${String(m).padStart(2, '0')}m ${String(sec).padStart(2, '0')}s` : 'The count has closed';
}

async function refresh() {
  try {
    const first = !state;
    state = await api('/api/state');
    deadline = Date.now() + state.contest.ends_in_s * 1000;
    render();
    tick();
    if (first) landOnShared();
  } catch (e) {
    if (!state) say($('#notice'), e.message, true);
  }
}

$('#mine-share').addEventListener('click', () => share(state.me.entry));
$('#mine-leave').addEventListener('click', () => {
  const m = state.me.entry;
  $('#mine-sure-text').textContent = `The photo and story will be deleted, and ${m.name}'s votes will leave the ranking. Money already raised still goes to ${m.shelter}. This cannot be undone.`;
  sure(true);
  $('#mine-no').focus();
});
$('#mine-no').addEventListener('click', () => { sure(false); $('#mine-leave').focus(); });
$('#mine-yes').addEventListener('click', async () => {
  const name = state.me.entry.name;
  $('#mine-yes').disabled = true;
  try { await api('/api/entries/withdraw', {}); 
    sure(false);
    $('#call p').textContent = `${name} has been withdrawn, and the photo is deleted. You can enter again whenever you like.`;
    await refresh();
    $('#call a').focus();
  }
  catch (e) { say($('#notice'), e.message, true); }
  $('#mine-yes').disabled = false;
  refresh();
});
refresh();
setInterval(refresh, 5000);
setInterval(tick, 1000);
