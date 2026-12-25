// Entry form. The photo is redrawn on the visitor's own device, which shrinks it and drops location data.
const $ = (sel, root = document) => root.querySelector(sel);
const form = $('#entry');
const MAX_SIDE = 1600;
let photo = null;   // data URL of the shrunk photo

function say(text, bad = false) {
  $('#msg').textContent = text;
  $('#msg').classList.toggle('bad', bad);
}

async function shrink(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  if (Math.min(bmp.width, bmp.height) < 400) throw new Error('That photo is too small. Each side needs at least 400 pixels.');
  // The short side stays at 400 or more, so a long thin photo is not refused by the server.
  const k = Math.min(1, Math.max(MAX_SIDE / Math.max(bmp.width, bmp.height), 400 / Math.min(bmp.width, bmp.height)));
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.86);
}

function moveCrop() {
  const at = `${form.focus.value * 100}% ${form.focus.value * 100}%`;
  $('#crop-wide').style.objectPosition = $('#crop-square').style.objectPosition = at;
}

form.file.addEventListener('change', async () => {
  photo = null;
  $('#crops').hidden = $('#focus-field').hidden = true;
  const file = form.file.files[0];
  if (!file) return;
  try { photo = await shrink(file); }
  catch (e) { say(e.message.startsWith('That photo') ? e.message : 'That file could not be read as a photo. Use a JPG, PNG or WebP.', true); form.file.value = ''; return; }
  say('');
  $('#crop-wide').src = $('#crop-square').src = photo;
  $('#crops').hidden = $('#focus-field').hidden = false;
  moveCrop();
});
form.focus.addEventListener('input', moveCrop);

const NEEDS = {
  file: 'Choose a photo of your pet.', name: "Type your pet's name.", age: 'Type an age from 1 to 40.',
  story: 'Write at least 10 characters about your pet.', owner: 'Type your first name.',
  shelter: 'Choose a shelter.', mine: 'Confirm that this is your pet and your photo.',
};

form.addEventListener('submit', async (ev) => {
  ev.preventDefault();
  form.querySelectorAll('[aria-invalid]').forEach(n => n.removeAttribute('aria-invalid'));
  const wrong = [...form.elements].find(n => n.name && !n.checkValidity());
  if (wrong) {
    wrong.setAttribute('aria-invalid', 'true');
    say(NEEDS[wrong.name] || 'Check this field.', true);
    wrong.focus();
    return;
  }
  const d = new FormData(form);
  const btn = $('button[type="submit"]', form);
  btn.disabled = true; btn.textContent = 'Sending…';
  try {
    const res = await fetch('/api/entries', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: d.get('name'), owner: d.get('owner'), species: d.get('species'), age: Number(d.get('age')),
        age_unit: d.get('age_unit'), shelter: d.get('shelter'), story: d.get('story'),
        photo: photo.split(',')[1], focus: Number(d.get('focus')), mine: true,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'Your entry could not be sent. Try again in a moment.');
    location.href = './#mine';
  } catch (e) {
    say(e.message, true);
    btn.disabled = false; btn.textContent = 'Enter the contest';
  }
});

(async () => {
  try {
    const s = await (await fetch('/api/state')).json();
    $('#shelters').replaceChildren(...s.shelters.map(name => {
      const label = document.createElement('label');
      label.className = 'check';
      const input = Object.assign(document.createElement('input'), { type: 'radio', name: 'shelter', value: name, required: true });
      label.append(input, Object.assign(document.createElement('span'), { textContent: name }));
      return label;
    }));
    const mine = s.me && s.me.entry;
    if (mine && ['pending', 'approved'].includes(mine.status)) {
      form.hidden = true;
      $('#deck').textContent = `${mine.name} is already entered. It is one pet per person, so the front page is where to go next.`;
    }
  } catch { say('The form could not load. Reload the page.', true); }
})();
