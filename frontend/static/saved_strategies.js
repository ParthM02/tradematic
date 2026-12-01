(() => {
  const rows = document.querySelector('#saved-rows');
  const message = document.querySelector('#saved-message');
  const current = document.querySelector('#saved-current');
  const reported = document.querySelector('#saved-reported');
  const pause = document.querySelector('#pause-strategy');
  const more = document.querySelector('#more-strategies');
  const refreshButton = document.querySelector('#refresh-strategies');
  const csrf = document.querySelector('[name=csrfmiddlewaretoken]').value;
  let versions = [], next = null, status = null, busy = false;
  async function request(url, options = {}) {
    const response = await fetch(url, {...options, headers: {...options.headers, 'X-CSRFToken': csrf}});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed.');
    return data;
  }
  function render() {
    rows.replaceChildren();
    const requested = status?.requested;
    if (current) {
      current.textContent = requested?.enabled ? `${requested.name} · v${requested.version} · ${requested.mode} requested` : 'No strategy requested';
      const actual = status?.reported;
      const live = status?.live;
      if (requested?.enabled && requested.mode === 'live') {
        reported.textContent = live?.state === 'active' && live.generation === requested.generation
          ? 'Pi confirmed live trading for this version.'
          : `Live worker ${live?.state || 'unavailable'}${live?.reason ? ' · ' + live.reason : ''}.`;
      }
      else if (!actual || actual.state === 'unknown') reported.textContent = 'Pi status is stale or unavailable.';
      else if (actual.state === 'error') reported.textContent = `Paper worker error: ${actual.reason || 'Review runner status.'}`;
      else if (requested && actual.generation === requested.generation && actual.state === 'loaded' && actual.version_id === requested.version_id) reported.textContent = 'Pi confirmed this version for paper trading.';
      else if ((!requested || !requested.enabled) && actual.state === 'paused' && (!requested || actual.generation === requested.generation)) reported.textContent = 'Pi confirmed the paused state.';
      else reported.textContent = 'Waiting for the Pi to confirm the latest request.';
      pause.disabled = busy || !requested?.enabled;
    }
    refreshButton.disabled = busy;
    for (const version of versions) {
      const row = document.createElement('article'); row.className = 'saved-row';
      const details = document.createElement('div');
      const title = document.createElement('h3'); title.textContent = version.name;
      const meta = document.createElement('p'); meta.className = 'muted';
      meta.textContent = `Version ${version.version} · Saved ${new Date(version.created_at).toLocaleString()}${requested?.enabled && requested.version_id === version.id ? ' · Requested' : ''}`;
      details.append(title, meta);
      const actions = document.createElement('div'); actions.className = 'saved-actions';
      const edit = document.createElement('a'); edit.className = 'quiet-button'; edit.textContent = 'View / edit script'; edit.href = `/playground/?version=${encodeURIComponent(version.id)}`;
      const paperRequested = requested?.enabled && requested.version_id === version.id && requested.mode === 'paper';
      actions.append(edit);
      if (pause) {
        const enable = document.createElement('button'); enable.className = 'quiet-button'; enable.type = 'button'; enable.textContent = paperRequested ? 'Paper requested' : 'Enable paper';
        enable.disabled = busy || paperRequested;
        enable.addEventListener('click', () => assign(true, version.id));
        actions.append(enable);
      }
      row.append(details, actions); rows.append(row);
    }
    message.textContent = versions.length ? `${versions.length} version${versions.length === 1 ? '' : 's'} shown.` : 'No saved strategies yet. Create one in the strategy lab.';
    more.hidden = next === null; more.disabled = busy;
  }
  async function refresh() {
    if (busy) return;
    busy = true; if (pause) pause.disabled = true;
    let errorMessage = '';
    try {
      const [list, state] = await Promise.all([request('/api/strategy/versions/'), pause ? request('/api/runner/status/') : {}]);
      versions = list.versions; next = list.next_offset; status = state; render();
    } catch (error) { errorMessage = error.message; if (current) { current.textContent = 'Status unavailable.'; reported.textContent = ''; } }
    finally { busy = false; if (status) render(); if (errorMessage) message.textContent = errorMessage; }
  }
  async function assign(enabled, versionId) {
    if (busy) return;
    busy = true; render();
    let errorMessage = '';
    try {
      await request('/api/strategy/assignment/', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({enabled, ...(enabled ? {version_id:versionId} : {})})});
      status = await request('/api/runner/status/');
    } catch (error) { errorMessage = error.message; }
    finally { busy = false; render(); if (errorMessage) message.textContent = errorMessage; }
  }
  pause?.addEventListener('click', () => assign(false));
  refreshButton.addEventListener('click', refresh);
  more.addEventListener('click', async () => {
    if (busy || next === null) return;
    busy = true; render();
    let errorMessage = '';
    try { const data = await request(`/api/strategy/versions/?offset=${next}`); const ids = new Set(versions.map(v => v.id)); versions.push(...data.versions.filter(v => !ids.has(v.id))); next = data.next_offset; }
    catch (error) { errorMessage = error.message; }
    finally { busy = false; render(); if (errorMessage) message.textContent = errorMessage; }
  });
  refresh();
})();
