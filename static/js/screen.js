// Screening page: webcam capture synchronised with the moving stimulus.
function initScreening(PID) {
  const $ = id => document.getElementById(id);
  const video = $('cam'), stage = $('stage'), dot = $('dot'), msg = $('stageMsg');
  const grab = document.createElement('canvas');
  grab.width = 640; grab.height = 480;
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  async function postJSON(url, body) {
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    let data = {};
    try { data = await res.json(); } catch (e) { data = { error: 'Server error (' + res.status + ')' }; }
    return { ok: res.ok, data };
  }

  $('camBtn').onclick = async () => {
    try {
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
      $('startBtn').disabled = false;
      $('liveStatus').textContent = 'Camera ready.';
    } catch (e) {
      $('liveStatus').textContent = 'Camera unavailable: ' + e.message + '. Use "Replay a recorded session" instead.';
    }
  };

  $('startBtn').onclick = async () => {
    $('startBtn').disabled = true;
    $('preview').style.display = 'none';
    const path = await (await fetch('/api/stimulus')).json();
    stage.scrollIntoView({ behavior: 'smooth', block: 'center' });
    for (const n of [3, 2, 1]) {
      msg.textContent = 'Keep your head still and follow the dot with your eyes… ' + n;
      await sleep(800);
    }
    msg.style.display = 'none';
    dot.style.display = 'block';
    const frames = [], targets = [], ctx = grab.getContext('2d');
    for (let i = 0; i < path.length; i++) {
      const [x, y] = path[i];
      dot.style.left = ((x + 1) / 2 * stage.clientWidth) + 'px';
      dot.style.top = ((y + 1) / 2 * stage.clientHeight) + 'px';
      $('prog').style.width = ((i + 1) / path.length * 100) + '%';
      await sleep(100);                       // let the eyes respond, then sample
      ctx.drawImage(video, 0, 0, grab.width, grab.height);
      frames.push(grab.toDataURL('image/jpeg', 0.8));
      targets.push([x, y]);
    }
    dot.style.display = 'none';
    msg.style.display = 'flex';
    msg.textContent = 'Analysing with CNN-LSTM…';
    const { ok, data } = await postJSON(`/api/patients/${PID}/screen/live`, { frames, targets });
    if (ok) { location.href = data.redirect; return; }
    msg.textContent = data.error || 'Analysis failed.';
    $('liveStatus').textContent = data.error || '';
    if (data.preview) { $('preview').src = data.preview; $('preview').style.display = 'block'; }
    $('startBtn').disabled = false;
    $('prog').style.width = 0;
  };

  $('sampleBtn').onclick = async () => {
    $('sampleBtn').disabled = true;
    $('sampleStatus').textContent = 'Running model…';
    const { ok, data } = await postJSON(`/api/patients/${PID}/screen/sample`, { class_id: +$('sampleClass').value });
    if (ok) location.href = data.redirect;
    else { $('sampleStatus').textContent = data.error; $('sampleBtn').disabled = false; }
  };

  // eye photo: an uploaded file or a held-out photo from the real dataset
  async function photoRequest(send) {
    $('photoBtn').disabled = $('photoSampleBtn').disabled = true;
    $('photoStatus').textContent = 'Locating eyes and running model…';
    let ok = false, data = {};
    try {
      const res = await send();
      ok = res.ok;
      data = res.data || await res.json();
    } catch (e) { data = { error: 'Server error.' }; }
    if (ok) { location.href = data.redirect; return; }
    $('photoStatus').textContent = data.error || 'Analysis failed.';
    $('photoBtn').disabled = $('photoSampleBtn').disabled = false;
  }

  $('photoBtn').onclick = () => {
    const file = $('photo').files[0];
    if (!file) { $('photoStatus').textContent = 'Choose a photo first.'; return; }
    const body = new FormData();
    body.append('photo', file);
    photoRequest(() => fetch(`/api/patients/${PID}/screen/image`, { method: 'POST', body }));
  };

  $('photoSampleBtn').onclick = () =>
    photoRequest(() => postJSON(`/api/patients/${PID}/screen/image-sample`, { class_id: +$('photoClass').value }));
}
