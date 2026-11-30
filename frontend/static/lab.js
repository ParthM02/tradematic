const form = document.querySelector('#form');
const assumptions = document.querySelector('#assumptions');
const canvas = document.querySelector('#chart');
const tooltip = document.querySelector('#tooltip');

// Keep each native select as the form value while presenting a consistent menu.
function enhanceSelect(select) {
  const wrapper = document.createElement('div');
  wrapper.className = 'custom-select';
  select.parentNode.insertBefore(wrapper, select);
  wrapper.append(select);
  select.hidden = true;
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'select-trigger';
  trigger.id = select.id + '-trigger';
  trigger.setAttribute('role', 'combobox');
  trigger.setAttribute('aria-haspopup', 'listbox');
  trigger.setAttribute('aria-expanded', 'false');
  const label = document.querySelector(`label[for="${select.id}"]`);
  if (label) {label.htmlFor = trigger.id; label.id = select.id + '-label'; trigger.setAttribute('aria-labelledby', label.id + ' ' + trigger.id);}
  const list = document.createElement('div');
  list.className = 'select-menu'; list.id = select.id + '-menu';
  list.setAttribute('role', 'listbox'); list.hidden = true;
  if (label) list.setAttribute('aria-labelledby', label.id);
  trigger.setAttribute('aria-controls', list.id);
  wrapper.append(trigger, list);
  let active = select.selectedIndex;
  const options = [...select.options].map((option, index) => {
    const item = document.createElement('div');
    item.id = select.id + '-option-' + index;
    item.className = 'select-option'; item.setAttribute('role', 'option');
    item.textContent = option.textContent; list.append(item);
    item.addEventListener('click', () => { choose(index); trigger.focus(); });
    item.addEventListener('mousemove', () => { active = index; refresh(); });
    return item;
  });
  function refresh() {
    trigger.textContent = select.options[select.selectedIndex].textContent;
    trigger.setAttribute('aria-activedescendant', options[active].id);
    options.forEach((item, index) => {
      item.setAttribute('aria-selected', String(index === select.selectedIndex));
      item.classList.toggle('is-active', index === active);
    });
  }
  function close() { list.hidden = true; trigger.setAttribute('aria-expanded', 'false'); }
  function open() {
    document.querySelectorAll('.custom-select').forEach(other => {
      if (other !== wrapper) { other.querySelector('.select-menu').hidden = true; other.querySelector('.select-trigger').setAttribute('aria-expanded', 'false'); }
    });
    active = select.selectedIndex; refresh(); list.hidden = false; trigger.setAttribute('aria-expanded', 'true');
  }
  function choose(index) {
    select.selectedIndex = index; active = index; refresh(); close();
    select.dispatchEvent(new Event('change', {bubbles: true}));
  }
  trigger.addEventListener('click', () => list.hidden ? open() : close());
  trigger.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (list.hidden) open();
      else { active = Math.max(0, Math.min(options.length - 1, active + (event.key === 'ArrowDown' ? 1 : -1))); refresh(); options[active].scrollIntoView({block: 'nearest'}); }
    } else if ((event.key === 'Enter' || event.key === ' ') && !list.hidden) {
      event.preventDefault(); choose(active);
    } else if (event.key === 'Escape' && !list.hidden) { event.preventDefault(); close(); }
    else if (event.key === 'Tab') close();
  });
  document.addEventListener('click', event => { if (!wrapper.contains(event.target)) close(); });
  select.addEventListener('change', () => { active = select.selectedIndex; refresh(); });
  refresh();
}
document.querySelectorAll('#form select, #script-builder select').forEach(enhanceSelect);

let mode = 'coin', chartData = null, selectedPoint = 0, requestNumber = 0;

function showView(view) {
  document.querySelectorAll('[data-view]').forEach(button => button.setAttribute('aria-selected', String(button.dataset.view === view)));
  document.querySelector('#config-panel').hidden = view !== 'config';
  document.querySelector('#replay-panel').hidden = view !== 'replay';
  if (view === 'replay' && chartData) drawChart();
}
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => showView(button.dataset.view)));
function selectMode(next) {
  mode = next;
  document.querySelectorAll('[data-mode]').forEach(tab => tab.classList.toggle('active', tab.dataset.mode === mode));
  document.querySelectorAll('[data-fields]').forEach(section => section.hidden = section.dataset.fields !== mode);
}
document.querySelectorAll('[data-mode]').forEach(tab => tab.addEventListener('click', () => selectMode(tab.dataset.mode)));
document.querySelector('#fee_model').addEventListener('change', event => document.querySelector('#fixed-fee').hidden = event.target.value !== 'fixed');
selectMode(mode);
function drawChart(index = null) {
  if (!chartData || canvas.hidden) return;
  const points = chartData.points, w = canvas.clientWidth, h = canvas.clientHeight, ratio = window.devicePixelRatio || 1;
  canvas.width = w * ratio; canvas.height = h * ratio;
  const ctx = canvas.getContext('2d'); ctx.scale(ratio, ratio);
  const values = points.map(p => p.equity), min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const first = points[0].time, duration = points.at(-1).time - first || 1;
  const x = p => (p.time - first) * w / duration, y = p => h - 20 - (p.equity - min) / span * (h - 40);
  ctx.strokeStyle = '#28312a'; ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {ctx.beginPath(); ctx.moveTo(0, h*i/4); ctx.lineTo(w, h*i/4); ctx.stroke();}
  ctx.beginPath(); points.forEach((p, i) => i ? ctx.lineTo(x(p), y(p)) : ctx.moveTo(x(p), y(p)));
  ctx.strokeStyle = '#b9f56c'; ctx.lineWidth = 2; ctx.stroke();
  if (index === null) {tooltip.hidden = true; return;}
  const p = points[index]; ctx.beginPath(); ctx.moveTo(x(p), 0); ctx.lineTo(x(p), h); ctx.strokeStyle = '#778a6d'; ctx.lineWidth = 1; ctx.stroke();
  ctx.beginPath(); ctx.arc(x(p), y(p), 4, 0, Math.PI * 2); ctx.fillStyle = '#b9f56c'; ctx.fill();
  const pnl = p.equity - chartData.capital;
  tooltip.textContent = `${new Date(p.time * 1000).toISOString().replace('T', ' ').slice(0, 16)} UTC  ·  P&L ${pnl < 0 ? '-' : '+'}$${Math.abs(pnl).toFixed(2)}  ·  Return ${(pnl / chartData.capital * 100).toFixed(2)}%  ·  Equity $${p.equity.toFixed(2)}`;
  tooltip.hidden = false;
}
canvas.addEventListener('mousemove', event => {
  if (!chartData) return;
  const points = chartData.points, rect = canvas.getBoundingClientRect();
  const target = points[0].time + Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * (points.at(-1).time - points[0].time);
  let lo = 0, hi = points.length - 1;
  while (lo < hi) {const mid = Math.floor((lo + hi) / 2); if (points[mid].time < target) lo = mid + 1; else hi = mid;}
  selectedPoint = lo > 0 && target - points[lo - 1].time < points[lo].time - target ? lo - 1 : lo;
  drawChart(selectedPoint);
});
canvas.addEventListener('mouseleave', () => drawChart());
canvas.addEventListener('keydown', event => {
  if (!chartData || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  event.preventDefault(); selectedPoint = Math.max(0, Math.min(chartData.points.length - 1, selectedPoint + (event.key === 'ArrowRight' ? 1 : -1))); drawChart(selectedPoint);
});
window.addEventListener('resize', () => { if (chartData && !canvas.hidden && !document.querySelector('#replay-panel').hidden) drawChart(); });
form.addEventListener('submit', async event => {
  event.preventDefault();
  const assets = [...document.querySelectorAll('input[name=asset]:checked')].map(input => input.value);
  if (!assets.length) {alert('Select at least one asset.'); return;}
  const run = ++requestNumber, runMode = mode;
  const message = document.querySelector('#message');
  chartData = null; tooltip.hidden = true; message.hidden = false; canvas.hidden = true; message.textContent = 'Reading historical data… this can take a moment.';
  for (const id of ['return','trades','equity','drawdown','sharpe','win_rate']) document.getElementById(id).textContent = '—';
  document.querySelector('#detail').textContent = 'RUNNING';
  document.querySelector('#mode-label').textContent = runMode === 'coin' ? 'COINS' : 'PREDICTION MARKETS';
  document.querySelector('#metric-assumptions').textContent = 'Sharpe uses consecutive observed UTC daily returns, annualized with √365 and a zero risk-free rate. Missing days are excluded; partial days count. Win rate counts positive net closed coin positions or settled contracts. Open positions are excluded.';
  assumptions.textContent = runMode === 'coin' ? 'Each asset receives an equal share of starting equity and trades independently. The previous minute’s signal executes at the next observed minute’s last bid/ask; stops and targets use minute-end bids. Gaps close positions at the last observed bid, which is optimistic during outages.' : 'Cash is shared across markets; proceeds become available after the configured settlement delay. Recorded spot and book updates drive the replay, and fills are estimates.';
  showView('replay');
  const ids = ['start','end','capital', ...(runMode === 'coin' ? ['rule','lookback','threshold','allocation','fee','stop_loss','take_profit','max_hold','cooldown'] : ['duration','side','entry_basis','entry_minute','max_age','spot_max_age','min_price','max_price','contracts','contract_fee','fee_model','max_spread','latency','settlement_delay','max_exposure','max_daily_loss','max_orders_per_contract'])];
  const params = new URLSearchParams({mode: runMode, ...Object.fromEntries(ids.map(id => [id, document.getElementById(id).value]))});
  assets.forEach(asset => params.append('asset', asset));
  try {
    const response = await fetch('/api/replay/?' + params); const data = await response.json();
    if (run !== requestNumber) return;
    if (!response.ok) throw new Error(data.error || 'Replay failed');
    document.querySelector('#return').textContent = data.return_pct.toFixed(2) + '%';
    document.querySelector('#trades').textContent = data.trades.toLocaleString();
    document.querySelector('#drawdown').textContent = data.drawdown.toFixed(2) + '%';
    document.querySelector('#sharpe').textContent = data.sharpe === null ? '—' : data.sharpe.toFixed(2);
    document.querySelector('#win_rate').textContent = data.win_rate === null ? '—' : data.win_rate.toFixed(1) + '%';
    document.querySelector('#equity').textContent = '$' + data.points.at(-1).equity.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
    document.querySelector('#detail').textContent = data.detail;
    if (runMode === 'prediction') { assumptions.textContent = data.assumptions; document.querySelector('#metric-assumptions').textContent = 'Portfolio equity is marked to recorded bids. Sharpe uses UTC daily closing equity, zero risk-free rate and √365 annualization; days without updates retain the last mark. Win rate counts profitable settled fills.'; }
    message.hidden = true; canvas.hidden = false; chartData = {...data, capital: Number(params.get('capital'))}; selectedPoint = 0;
    if (!document.querySelector('#replay-panel').hidden) drawChart();
  } catch (error) { if (run === requestNumber) {message.textContent = error.message; document.querySelector('#detail').textContent = 'REPLAY FAILED';} }
});

const scriptEditor = document.querySelector('#strategy-source');
const scriptStatus = document.querySelector('#script-status');
const downloadScript = document.querySelector('#download-script');
let compiledArtifact = null;
function authorMode(script) {
  document.querySelector('#easy-builder').hidden = script;
  document.querySelector('#script-builder').hidden = !script;
  document.querySelector('#easy-view').setAttribute('aria-pressed', String(!script));
  document.querySelector('#script-view').setAttribute('aria-pressed', String(script));
}
document.querySelector('#easy-view').addEventListener('click', () => authorMode(false));
document.querySelector('#script-view').addEventListener('click', () => authorMode(true));
function scriptMessage(text, error = false) { scriptStatus.textContent = text; scriptStatus.classList.toggle('error', error); }
scriptEditor.addEventListener('input', () => { compiledArtifact = null; downloadScript.disabled = true; scriptMessage('Script changed. Validate it to generate a new file.'); });
document.querySelector('#validate-script').addEventListener('click', async () => {
  const source = scriptEditor.value;
  compiledArtifact = null; downloadScript.disabled = true; scriptMessage('Validating…');
  try {
    const csrf = form.querySelector('[name=csrfmiddlewaretoken]').value;
    const response = await fetch('/api/strategy/compile/', {method:'POST', headers:{'Content-Type':'application/json','X-CSRFToken':csrf}, body:JSON.stringify({source})});
    const result = await response.json();
    if (source !== scriptEditor.value) return;
    if (!response.ok) throw new Error(result.line ? `Line ${result.line}, column ${result.column}: ${result.error}` : result.error || 'Validation failed.');
    compiledArtifact = result.artifact; downloadScript.disabled = false;
    scriptMessage(`Validated. ${compiledArtifact.strategy.rules.length} rule(s) · SHA-256 ${compiledArtifact.sha256.slice(0, 12)}…`);
  } catch (error) { if (source === scriptEditor.value) scriptMessage(error.message, true); }
});
downloadScript.addEventListener('click', () => {
  if (!compiledArtifact) return;
  const blob = new Blob([JSON.stringify(compiledArtifact, null, 2) + '\n'], {type:'application/json'});
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = 'tradematic-strategy.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
const savedStrategy = document.querySelector('#saved-strategy');
const moreSaved = document.querySelector('#more-saved');
let nextSavedOffset = null;
let savedListGeneration = 0;
async function strategyRequest(url, options = {}) {
  const csrf = form.querySelector('[name=csrfmiddlewaretoken]').value;
  const response = await fetch(url, {...options, headers: {...options.headers, 'X-CSRFToken': csrf}});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Strategy request failed.');
  return data;
}
async function appendSaved(offset, generation) {
  const data = await strategyRequest(`/api/strategy/versions/?offset=${offset}`);
  if (generation !== savedListGeneration) return;
  const existing = new Set(Array.from(savedStrategy.options, option => option.value));
  for (const version of data.versions) if (!existing.has(version.id)) savedStrategy.add(new Option(`${version.name} · v${version.version}`, version.id));
  nextSavedOffset = data.next_offset;
  moreSaved.hidden = nextSavedOffset === null;
}
async function refreshSaved() {
  const generation = ++savedListGeneration;
  savedStrategy.replaceChildren(new Option('Select a saved version', ''));
  nextSavedOffset = null; moreSaved.hidden = true;
  await appendSaved(0, generation);
}
refreshSaved().catch(error => scriptMessage(error.message, true));
moreSaved.addEventListener('click', async () => {
  if (moreSaved.disabled || nextSavedOffset === null) return;
  moreSaved.disabled = true;
  try { await appendSaved(nextSavedOffset, savedListGeneration); } catch (error) { scriptMessage(error.message, true); }
  finally { moreSaved.disabled = false; }
});
const saveScript = document.querySelector('#save-script');
saveScript.addEventListener('click', async () => {
  if (saveScript.disabled) return;
  saveScript.disabled = true;
  const source = scriptEditor.value;
  try {
    const result = await strategyRequest('/api/strategy/versions/', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({source})});
    try { await refreshSaved(); savedStrategy.value = result.id; }
    catch { scriptMessage(`Saved ${result.name} · v${result.version}, but the saved list could not be refreshed.`, true); return; }
    scriptMessage(source === scriptEditor.value ? `Saved ${result.name} · v${result.version}. Saving does not activate trading.` : `Saved ${result.name} · v${result.version}; newer edits are not saved.`);
  } catch (error) { scriptMessage(error.message, true); }
  finally { saveScript.disabled = false; }
});
document.querySelector('#load-script').addEventListener('click', async () => {
  if (!savedStrategy.value) { scriptMessage('Choose a saved version.', true); return; }
  const selection = savedStrategy.value, currentSource = scriptEditor.value;
  if (currentSource.trim() && !window.confirm('Replace the current script with the saved version?')) return;
  try {
    const data = await strategyRequest(`/api/strategy/versions/${selection}/`);
    if (scriptEditor.value !== currentSource || savedStrategy.value !== selection) { scriptMessage('Load cancelled because the script or selection changed.'); return; }
    scriptEditor.value = data.artifact.source; scriptEditor.dispatchEvent(new Event('input'));
    scriptMessage(`Loaded version ${data.version}. Validate it before downloading.`);
  } catch (error) { scriptMessage(error.message, true); }
});
const activateScript = document.querySelector('#activate-script'), deactivateScript = document.querySelector('#deactivate-script');
async function requestAssignment(enabled) {
  if (activateScript.disabled || deactivateScript.disabled) return;
  if (enabled && !savedStrategy.value) { scriptMessage('Choose a saved version.', true); return; }
  const version_id = savedStrategy.value;
  activateScript.disabled = deactivateScript.disabled = true;
  try {
    await strategyRequest('/api/strategy/assignment/', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({enabled, ...(enabled ? {version_id} : {})})});
    scriptMessage(enabled ? 'Activation requested. The Pi will load it on its next poll; trading is not implemented.' : 'Pause requested. The Pi will apply it on its next poll.');
  } catch (error) { scriptMessage(error.message, true); }
  finally { activateScript.disabled = deactivateScript.disabled = false; }
}
activateScript.addEventListener('click', () => requestAssignment(true));
deactivateScript.addEventListener('click', () => requestAssignment(false));
document.querySelector('#script-fee-model').addEventListener('change', event => document.querySelector('#script-fixed-fee').hidden = event.target.value !== 'fixed');
document.querySelector('#generate-script').addEventListener('click', async () => {
  if (mode !== 'prediction') { scriptMessage('Select Prediction markets in the easy builder before creating a script.', true); return; }
  if (scriptEditor.value.trim() && !window.confirm('Replace the current script with the easy builder strategy?')) return;
  const ids = ['duration','side','entry_basis','entry_minute','min_price','max_price','max_spread','contracts','max_exposure','max_daily_loss','max_orders_per_contract'];
  const params = new URLSearchParams(Object.fromEntries(ids.map(id => [id, document.getElementById(id).value])));
  document.querySelectorAll('input[name=asset]:checked').forEach(input => params.append('asset', input.value));
  try {
    const response = await fetch('/api/strategy/builder/?' + params); const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not generate strategy.');
    scriptEditor.value = data.source; scriptEditor.dispatchEvent(new Event('input'));
    for (const [target, source] of [['script-start','start'],['script-end','end'],['script-capital','capital'],['script-fee','contract_fee'],['script-book-age','max_age'],['script-spot-age','spot_max_age'],['script-latency','latency'],['script-settlement-delay','settlement_delay'],['script-fee-model','fee_model']]) {
      document.getElementById(target).value = document.getElementById(source).value;
      document.getElementById(target).dispatchEvent(new Event('change', {bubbles:true}));
    }
    scriptMessage('Builder strategy and replay settings copied. Both views use the same prediction replay.');
  } catch (error) { scriptMessage(error.message, true); }
});

document.querySelector('#run-script').addEventListener('click', async () => {
  const source = scriptEditor.value, start = document.querySelector('#script-start').value, end = document.querySelector('#script-end').value;
  const capital = Number(document.querySelector('#script-capital').value), fee = Number(document.querySelector('#script-fee').value);
  const book_age = Number(document.querySelector('#script-book-age').value), spot_age = Number(document.querySelector('#script-spot-age').value), latency = Number(document.querySelector('#script-latency').value), settlement_delay = Number(document.querySelector('#script-settlement-delay').value), fee_model = document.querySelector('#script-fee-model').value;
  const run = ++requestNumber, message = document.querySelector('#message');
  chartData = null; tooltip.hidden = true; message.hidden = false; canvas.hidden = true;
  message.textContent = 'Replaying recorded markets… this can take a moment.';
  for (const id of ['return','trades','equity','drawdown','sharpe','win_rate']) document.getElementById(id).textContent = '—';
  document.querySelector('#mode-label').textContent = 'SCRIPT REPLAY';
  document.querySelector('#metric-assumptions').textContent = 'Portfolio equity is marked to recorded bids. Sharpe uses UTC daily closing equity, zero risk-free rate and √365 annualization; days without updates retain the last mark. Win rate counts profitable settled fills.';
  document.querySelector('#detail').textContent = 'RUNNING';
  assumptions.textContent = 'Recorded spot and book updates in receive-time order. Cash is reserved and positions are marked to recorded bids; resting limits use a conservative trade-through assumption. Skipped data and gaps can change results.';
  showView('replay');
  try {
    const csrf = form.querySelector('[name=csrfmiddlewaretoken]').value;
    const response = await fetch('/api/strategy/replay/', {method:'POST', headers:{'Content-Type':'application/json','X-CSRFToken':csrf}, body:JSON.stringify({source,start,end,capital,fee,book_age,spot_age,latency,settlement_delay,fee_model})});
    const data = await response.json(); if (run !== requestNumber) return;
    if (!response.ok) throw new Error(data.error || 'Replay failed.');
    document.querySelector('#return').textContent = data.return_pct.toFixed(2) + '%';
    document.querySelector('#trades').textContent = data.trades.toLocaleString();
    document.querySelector('#drawdown').textContent = data.drawdown.toFixed(2) + '%';
    document.querySelector('#sharpe').textContent = data.sharpe === null ? '—' : data.sharpe.toFixed(2);
    document.querySelector('#win_rate').textContent = data.win_rate === null ? '—' : data.win_rate.toFixed(1) + '%';
    document.querySelector('#equity').textContent = '$' + data.points.at(-1).equity.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
    document.querySelector('#detail').textContent = data.detail;
    assumptions.textContent = data.assumptions;
    message.hidden = true; canvas.hidden = false; chartData = {...data, capital}; selectedPoint = 0;
    if (!document.querySelector('#replay-panel').hidden) drawChart();
  } catch(error) { if (run === requestNumber) { message.textContent = error.message; document.querySelector('#detail').textContent = 'REPLAY FAILED'; } }
});
