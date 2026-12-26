'use strict';
const find = id => document.getElementById(id);
const media = find('film'),
  start = find('start'),
  seek = find('timeline'),
  play = find('play'),
  full = find('full'),
  mute = find('mute');
const wave = find('wave'),
  ctx = wave.getContext('2d'),
  hint = find('hover');
const time = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
const span = 65;
let last = -1,
  anim = 0;

function buttonLabel(button, icon, label) {
  button.setAttribute('aria-label', label);
  button.querySelector('use').setAttribute('href', '#' + icon);
}

function showError() {
  start.hidden = true;
  find('missing').hidden = false;
}

function showPicture() {
  start.hidden = true;
}

function go(t, run) {
  showPicture();
  media.currentTime = Math.max(0, Math.min(t, span));
  update();
  if (run) begin();
}

// A seek to the last frame can settle before the browser fires "ended".
function atEnd() {
  return media.currentTime >= span - 0.025;
}

function begin() {
  showPicture();
  if (atEnd()) media.currentTime = 0;
  media.play().catch(err => {
    if (err.name === 'NotSupportedError') showError();
    else if (err.name !== 'AbortError') media.controls = true;
  });
}

function toggle() {
  if (media.paused || atEnd()) begin();
  else media.pause();
}

async function maximize() {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (find('cinema').requestFullscreen) await find('cinema').requestFullscreen();
    else if (media.webkitEnterFullscreen) media.webkitEnterFullscreen();
  } catch {
    media.controls = true;
  }
}
// Chapter buttons play from the transition. Transcript timestamps pause on its settled frame.
const buttons = chapters.map(({
  at,
  read,
  label,
  text
}) => {
  const li = document.createElement('li'),
    button = document.createElement('button'),
    stamp = document.createElement('span');
  stamp.textContent = time(at);
  button.append(stamp, label);
  button.title = 'Play from ' + time(at) + ' · ' + label;
  button.addEventListener('click', () => {
    go(at, true);
    const screen = find('screen').getBoundingClientRect();
    if (screen.top < 0 || screen.bottom > innerHeight) find('cinema').scrollIntoView({
      block: 'center'
    });
  });
  li.append(button);
  find('chapters').append(li);
  const title = document.createElement('h3'),
    still = document.createElement('button'),
    p = document.createElement('p');
  still.textContent = time(read);
  still.title = 'Pause at the key frame';
  still.setAttribute('aria-label', 'Pause at ' + label);
  still.addEventListener('click', () => {
    media.pause();
    go(read, false);
    find('cinema').scrollIntoView({
      block: 'center'
    });
    play.focus({
      preventScroll: true
    });
  });
  title.append(still, label);
  p.textContent = text;
  find('copy').append(title, p);
  return button;
});

function fit() {
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  wave.width = Math.round(wave.clientWidth * ratio);
  wave.height = Math.round(wave.clientHeight * ratio);
  draw();
}

function draw() {
  const w = wave.width,
    h = wave.height,
    dpr = h / 40;
  if (!h || !w) return;
  const fraction = media.currentTime / span;
  ctx.clearRect(0, 0, w, h);
  const n = Math.max(1, Math.min(waveform.length, Math.floor(w / (3.6 * dpr))));
  const step = w / n;
  for (let i = 0; i < n; i++) {
    const sample = waveform[Math.floor(i * waveform.length / n)] / 100;
    const v = (.105 + sample ** 1.42 * .66) * h;
    ctx.fillStyle = i / n < fraction ? '#75f4d0' : '#5c6a79';
    ctx.fillRect(Math.round((i + .5) * step), Math.round((h - v) * .5), Math.max(1, Math.round(step * .55)), Math.round(v));
  }
  ctx.fillStyle = '#b4bfcb';
  for (const chapter of chapters.slice(1)) ctx.fillRect(Math.round(w * chapter.at / span), h - 4 * dpr, 1.1 * dpr, 3 * dpr);
  ctx.fillStyle = '#f5ffff';
  ctx.fillRect(Math.max(0, Math.round((w - 1.45 * dpr) * fraction)), 1, 1.6 * dpr, h - 2);
}

function update() {
  const t = Math.min(media.currentTime, span);
  const idx = chapters.reduce((index, cur, i) => cur.at <= t + .0002 ? i : index, 0);
  if (idx !== last) {
    buttons.forEach((b, i) => {
      if (i === idx) b.setAttribute('aria-current', 'true');
      else b.removeAttribute('aria-current');
    });
    find('now').textContent = chapters[idx].label;
    find('summary').textContent = chapters[idx].text;
    last = idx;
  }
  find('clock').textContent = time(t);
  seek.value = String(t);
  seek.setAttribute('aria-valuetext', time(t) + ' / ' + time(span) + ' · ' + chapters[idx].label);
  draw();
}

function loop() {
  if (media.paused || media.ended) return;
  update();
  anim = requestAnimationFrame(loop);
}
play.addEventListener('click', toggle);
media.addEventListener('click', toggle);
start.addEventListener('click', () => {
  begin();
  play.focus({
    preventScroll: true
  });
});
mute.addEventListener('click', () => {
  media.muted = !media.muted;
});
full.addEventListener('click', maximize);
seek.addEventListener('input', () => go(Number(seek.value), false));
seek.addEventListener('keydown', e => {
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  e.preventDefault();
  go(media.currentTime + (e.key === 'ArrowLeft' ? -5 : 5), false);
});
seek.addEventListener('pointermove', e => {
  let x = Math.max(0, Math.min(e.offsetX, seek.clientWidth));
  hint.hidden = false;
  hint.textContent = time(span * x / seek.clientWidth);
  hint.style.left = x + 'px';
});
for (const event of ['pointerleave', 'pointercancel', 'pointerup']) seek.addEventListener(event, () => {
  hint.hidden = true;
});
media.addEventListener('play', () => {
  showPicture();
  buttonLabel(play, 'pause', 'Pause');
  cancelAnimationFrame(anim);
  loop();
});
media.addEventListener('pause', () => {
  buttonLabel(play, 'triangle', 'Play');
  cancelAnimationFrame(anim);
  update();
});
function syncButton() {
  if (atEnd()) buttonLabel(play, 'home', 'Replay from the beginning');
  else if (media.paused) buttonLabel(play, 'triangle', 'Play');
  else buttonLabel(play, 'pause', 'Pause');
  update();
}
media.addEventListener('ended', syncButton);
media.addEventListener('seeked', syncButton);
media.addEventListener('loadedmetadata', update);
media.addEventListener('error', showError);
media.addEventListener('volumechange', () => buttonLabel(mute, media.muted ? 'silent' : 'audio', media.muted ? 'Unmute' : 'Mute'));
document.addEventListener('fullscreenchange', () => buttonLabel(full, document.fullscreenElement ? 'exit' : 'wide', document.fullscreenElement ? 'Exit full screen' : 'Full screen'));
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.shiftKey || e.altKey || e.metaKey || e.target.matches('textarea,input,select')) return;
  switch (e.key.toLowerCase()) {
    case ' ':
      if (e.target.matches('button,summary,a')) return;
      toggle();
      break;
    case 'k':
      toggle();
      break;
    case 'm':
      media.muted = !media.muted;
      break;
    case 'f':
      maximize();
      break;
    case 'arrowleft':
      go(media.currentTime - 5, false);
      break;
    case 'arrowright':
      go(media.currentTime + 5, false);
      break;
    default:
      return;
  }
  e.preventDefault();
});
if (media.error) showError();
media.controls = false;
document.documentElement.classList.add('ready');
new ResizeObserver(fit).observe(wave);
fit();
update();

// The README play link requests playback. If autoplay with audio is blocked,
// leave the accessible play target and the poster intact.
if (location.hash === '#watch' && !media.error) {
  media.play().catch(err => {
    if (err.name === 'NotSupportedError') showError();
  });
}
