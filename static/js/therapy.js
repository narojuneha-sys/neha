// Adaptive Tumbling-E training with a 2-down / 1-up staircase and simulated
// LCD shutter occlusion of the stronger eye.
function initTherapy({ pid, plan, maxLevel }) {
  const $ = id => document.getElementById(id);
  const opto = $('opto'), fb = $('fb'), overlay = $('overlay');
  const ROT = { right: 0, down: 90, left: 180, up: 270 };
  const DIRS = Object.keys(ROT);
  const TIMEOUT_MS = 4000;

  let level = plan.start_level, maxReached = level, streak = 0;
  let trials = 0, correct = 0, rts = [], current = null, shownAt = 0;
  let running = false, endAt = 0, startedAt = 0, trialTimer = null, clockTimer = null, shutterTimer = null;

  // stimulus size and contrast shrink as the level rises
  const sizePx = l => Math.max(8, 150 * Math.pow(0.85, l - 1));
  const contrast = l => Math.max(0.12, 1 - 0.045 * (l - 1));

  function showTrial() {
    current = DIRS[Math.floor(Math.random() * 4)];
    const c = contrast(level);
    const shade = Math.round(128 * (1 - c));        // on mid-grey (128) background
    opto.style.fontSize = sizePx(level) + 'px';
    opto.style.color = `rgb(${shade},${shade},${shade})`;
    opto.style.transform = `rotate(${ROT[current]}deg)`;
    opto.style.visibility = 'visible';
    shownAt = performance.now();
    clearTimeout(trialTimer);
    trialTimer = setTimeout(() => answer(null), TIMEOUT_MS);
  }

  function answer(dir) {
    if (!running || !current) return;
    clearTimeout(trialTimer);
    const ok = dir === current;
    trials++;
    if (ok) {
      correct++;
      rts.push(performance.now() - shownAt);
      if (++streak >= 2) { level = Math.min(maxLevel, level + 1); streak = 0; }
    } else {
      streak = 0;
      level = Math.max(1, level - 1);
    }
    maxReached = Math.max(maxReached, level);
    fb.textContent = ok ? '✓' : (dir ? '✗' : 'too slow');
    fb.style.color = ok ? '#135c3f' : '#8f2424';
    current = null;
    opto.style.visibility = 'hidden';
    updateStats();
    setTimeout(() => { fb.textContent = ''; if (running) showTrial(); }, 350);
  }

  function updateStats() {
    $('sLevel').textContent = `${level} / ${maxLevel}`;
    $('sTrials').textContent = trials;
    $('sAcc').textContent = trials ? Math.round(correct / trials * 100) + '%' : '-';
    $('sRt').textContent = rts.length ? Math.round(avg(rts)) + ' ms' : '-';
  }
  const avg = a => a.reduce((x, y) => x + y, 0) / a.length;

  // ---- LCD shutter ----
  function setLens(eye, opacity) {
    const lens = document.querySelector(`#glasses .lens[data-eye="${eye}"]`);
    if (lens) lens.setAttribute('fill-opacity', opacity);
  }
  function pushShutter(state) {
    fetch(`/api/patients/${pid}/shutter`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state) }).catch(() => {});
  }
  function startShutter() {
    if (plan.occluded_eye === 'none') return;
    const period = 1000 / plan.frequency_hz;
    let last = null;
    shutterTimer = setInterval(() => {
      const opaque = ((performance.now() - startedAt) % period) < plan.duty_cycle * period;
      setLens(plan.occluded_eye, opaque ? 0.92 : 0);
      if (opaque !== last) {
        last = opaque;
        pushShutter({ left: plan.occluded_eye === 'left' && opaque ? 1 : 0,
                      right: plan.occluded_eye === 'right' && opaque ? 1 : 0 });
      }
    }, 30);
  }
  function stopShutter() {
    clearInterval(shutterTimer);
    setLens('left', 0); setLens('right', 0);
    pushShutter({ left: 0, right: 0 });
  }

  // ---- session ----
  function start() {
    const seconds = +$('dur').value;
    running = true;
    startedAt = performance.now();
    endAt = startedAt + seconds * 1000;
    overlay.style.display = 'none';
    startShutter();
    clockTimer = setInterval(() => {
      const left = Math.max(0, endAt - performance.now());
      $('sTime').textContent = Math.floor(left / 60000) + ':' + String(Math.floor(left / 1000) % 60).padStart(2, '0');
      if (left <= 0) finish();
    }, 250);
    showTrial();
  }

  async function finish() {
    running = false;
    clearInterval(clockTimer);
    clearTimeout(trialTimer);
    stopShutter();
    opto.style.visibility = 'hidden';
    overlay.style.display = 'flex';
    const summary = { duration_s: Math.round((performance.now() - startedAt) / 1000), trials, correct,
      avg_reaction_ms: rts.length ? avg(rts) : 0, max_level: maxReached, final_level: level };
    overlay.innerHTML = `<h2>Session complete</h2>
      <p>${trials} trials · ${trials ? Math.round(correct / trials * 100) : 0}% correct · highest level ${maxReached}</p>
      <p id="saveMsg">Saving…</p>`;
    if (!trials) { $('saveMsg').textContent = 'No trials completed, so nothing was saved.'; return; }
    const res = await fetch(`/api/patients/${pid}/therapy`, { method: 'POST',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(summary) });
    const data = await res.json();
    if (!res.ok) { $('saveMsg').textContent = data.error || 'Could not save.'; return; }
    const np = data.next_plan;
    $('saveMsg').innerHTML = `Saved. <strong>Next session:</strong> start at level ${np.start_level}` +
      (np.occluded_eye !== 'none' ? `, ${Math.round(np.duty_cycle * 100)}% occlusion of the ${np.occluded_eye} eye, ${np.session_minutes} min.` : '.') +
      `<br><span class="small">${np.note}</span><br><br><a class="btn" href="${data.redirect}">View progress</a>`;
  }

  $('startBtn').onclick = start;
  document.querySelectorAll('.arrows button').forEach(b => b.onclick = () => answer(b.dataset.dir));
  document.addEventListener('keydown', e => {
    const map = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right' };
    if (map[e.key] && running) { e.preventDefault(); answer(map[e.key]); }
  });
  opto.style.visibility = 'hidden';
}
