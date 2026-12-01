const asset = document.querySelector('#asset'), duration = document.querySelector('#duration'), date = document.querySelector('#date');
const market = document.querySelector('#market'), plots = document.querySelector('#plots'), message = document.querySelector('#viewer-message');
const previous = document.querySelector('#previous'), next = document.querySelector('#next'), tooltip = document.querySelector('#viewer-tooltip');
let markets = [], data = null, listRequest = 0, seriesRequest = 0;
const charts = [document.querySelector('#contract-chart'), document.querySelector('#spot-chart')];
const fmtTime = ms => new Date(ms).toISOString().slice(11,16);
function setMessage(text) { message.textContent = text; message.hidden = false; plots.hidden = true; data = null; }
function rebuildMarketSelect() {
  const wrapper = market.closest('.custom-select');
  if (wrapper) { wrapper.replaceWith(market); market.hidden = false; document.querySelector('#market-label').htmlFor = 'market'; }
  enhanceSelect(market);
}
function updateNavigation() {
  const i = market.selectedIndex;
  previous.disabled = i <= 0 || !markets.length; next.disabled = i < 0 || i >= markets.length - 1;
  document.querySelector('#market-count').textContent = markets.length ? `${i + 1} of ${markets.length} contracts` : 'No contracts';
}
async function loadMarkets() {
  const request = ++listRequest; ++seriesRequest;
  setMessage('Finding recorded contracts…'); previous.disabled = true; next.disabled = true;
  try {
    const params = new URLSearchParams({asset: asset.value, duration: duration.value, date: date.value});
    const response = await fetch('/api/markets/?' + params); const result = await response.json();
    if (request !== listRequest) return;
    if (!response.ok) throw new Error(result.error || 'Could not load contracts.');
    markets = result.markets; market.replaceChildren();
    if (!markets.length) {const option = document.createElement('option'); option.value = ''; option.textContent = 'No contracts on this date'; market.append(option); rebuildMarketSelect(); updateNavigation(); setMessage('No recorded contracts found for this asset and date.'); return;}
    markets.forEach(item => {const option = document.createElement('option'); option.value = item.ticker; option.textContent = `${fmtTime(item.open_ms)}–${fmtTime(item.close_ms)} UTC · ${item.ticker}${item.strike == null ? ' · strike unavailable' : ' · $' + item.strike.toLocaleString(undefined, {maximumFractionDigits: 8})}`; market.append(option);});
    rebuildMarketSelect(); updateNavigation(); await loadSeries();
  } catch (error) { if (request === listRequest) setMessage(error.message); }
}
async function loadSeries() {
  const request = ++seriesRequest; updateNavigation(); setMessage('Loading recorded quotes and spot data…');
  try {
    const response = await fetch('/api/market-series/?' + new URLSearchParams({asset:asset.value,duration:duration.value,date:date.value,ticker:market.value}));
    const result = await response.json(); if (request !== seriesRequest) return;
    if (!response.ok) throw new Error(result.error || 'Could not load market.');
    if (!result.quotes.length && !result.spot.length) throw new Error('No recorded quotes or spot updates for this contract.');
    data = result; document.querySelector('#chart-title').textContent = result.market.ticker;
    const strike = result.market.strike;
    document.querySelector('#chart-strike').textContent = strike == null ? 'Strike unavailable in recorded metadata' : `Strike $${strike.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 8})}`;
    document.querySelector('#chart-subtitle').textContent = `${new Date(result.market.open_ms).toISOString().slice(0,10)} · ${fmtTime(result.market.open_ms)}–${fmtTime(result.market.close_ms)} UTC`;
    document.querySelector('#chart-duration').textContent = duration.value === '15m' ? '15 MIN' : '1 HOUR';
    document.querySelector('#spot-title').textContent = asset.value + ' / USD midpoint';
    message.hidden = true; plots.hidden = false; tooltip.textContent = 'Move over either chart to inspect a time.'; drawAll();
  } catch (error) { if (request === seriesRequest) setMessage(error.message); }
}
function drawChart(canvas, type, focus = null) {
  if (!data) return;
  const ctx = canvas.getContext('2d'), w = canvas.clientWidth, h = canvas.clientHeight, ratio = window.devicePixelRatio || 1;
  if (!w || !h) return; canvas.width = w*ratio; canvas.height = h*ratio; ctx.scale(ratio,ratio);
  const left = 66, right = 15, top = 12, bottom = 30, width = w-left-right, height = h-top-bottom;
  const start = data.market.open_ms, end = data.market.close_ms, x = t => left + (t-start)/(end-start)*width;
  const values = type === 'contract' ? [0,1] : data.spot.map(p => p.price);
  let min = Math.min(...values), max = Math.max(...values);
  if (!values.length) {ctx.fillStyle='#89958c'; ctx.fillText('No recorded updates',left,top+35); return;}
  if (type === 'spot') {const pad = Math.max((max-min)*0.1, max*0.00001); min-=pad; max+=pad; document.querySelector('#strike-legend').hidden = data.market.strike == null || data.market.strike < min || data.market.strike > max;}
  const y = v => top + (max-v)/(max-min || 1)*height;
  ctx.font = '12px DM Sans, sans-serif'; ctx.fillStyle = '#89958c'; ctx.strokeStyle = '#28312a'; ctx.lineWidth=1;
  for (let i=0;i<=4;i++) {const v=max-(max-min)*i/4, yy=top+height*i/4; ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(w-right,yy);ctx.stroke();ctx.fillText(type==='contract' ? `${Math.round(v*100)}¢` : v.toLocaleString(undefined,{maximumFractionDigits:2}),0,yy+4);}
  for (let i=0;i<=4;i++) {const t=start+(end-start)*i/4, label=fmtTime(t);ctx.fillText(label, Math.min(w-right-30,Math.max(left,x(t)-15)),h-5);}
  function line(points, field, color) {
    ctx.beginPath(); let last = null;
    for (const p of points) {const v=p[field]; if (v == null || !Number.isFinite(v)) {last=null;continue;} if (last === null || p.time-last > 15000) ctx.moveTo(x(p.time),y(v)); else ctx.lineTo(x(p.time),y(v)); last=p.time;}
    ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();
  }
  if(type==='contract'){line(data.quotes,'bid','#b9f56c');line(data.quotes,'ask','#77c5b8');} else {
    line(data.spot,'price','#e7b46a');
    if (data.market.strike != null && data.market.strike >= min && data.market.strike <= max) {
      ctx.setLineDash([5, 5]); ctx.beginPath(); ctx.moveTo(left,y(data.market.strike)); ctx.lineTo(w-right,y(data.market.strike)); ctx.strokeStyle='#adb8ad';ctx.lineWidth=1;ctx.stroke();ctx.setLineDash([]);
    }
  }
  if(focus!==null){ctx.beginPath();ctx.moveTo(x(focus),top);ctx.lineTo(x(focus),h-bottom);ctx.strokeStyle='#8c9b8c';ctx.lineWidth=1;ctx.stroke();}
}
function drawAll(focus=null) {drawChart(charts[0],'contract',focus);drawChart(charts[1],'spot',focus);}
function nearest(points,time) {let lo=0,hi=points.length;while(lo<hi){let mid=(lo+hi)>>1;if(points[mid].time<time)lo=mid+1;else hi=mid;}const candidates=[points[lo-1],points[lo]].filter(Boolean);const p=candidates.sort((a,b)=>Math.abs(a.time-time)-Math.abs(b.time-time))[0];return p && Math.abs(p.time-time)<=7500?p:null;}
charts.forEach(canvas => canvas.addEventListener('mousemove', event => {
  if (!data) return; const rect=canvas.getBoundingClientRect(), fraction=Math.max(0,Math.min(1,(event.clientX-rect.left-66)/(rect.width-81)));
  const time=data.market.open_ms+fraction*(data.market.close_ms-data.market.open_ms), q=nearest(data.quotes,time), s=nearest(data.spot,time);
  const cents=v=>v==null?'—':(v*100).toFixed(1)+'¢';
  tooltip.textContent = `${new Date(time).toISOString().slice(11,19)} UTC  ·  YES bid ${q?cents(q.bid):'—'}  ·  YES ask ${q?cents(q.ask):'—'}  ·  ${asset.value} spot ${s?'$'+s.price.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2}):'—'}`;
  drawAll(time);
}));
charts.forEach(canvas=>canvas.addEventListener('mouseleave',()=>{if(data)drawAll();}));
window.addEventListener('resize',()=>{if(data)drawAll();});
[asset,duration,date].forEach(element=>element.addEventListener('change',loadMarkets));
market.addEventListener('change',loadSeries);
previous.addEventListener('click',()=>{if(market.selectedIndex>0){market.selectedIndex--;market.dispatchEvent(new Event('change',{bubbles:true}));}});
next.addEventListener('click',()=>{if(market.selectedIndex<markets.length-1){market.selectedIndex++;market.dispatchEvent(new Event('change',{bubbles:true}));}});
loadMarkets();

const snapshotForm = document.querySelector('#kaggle-snapshot-form');
const snapshotButton = document.querySelector('#fetch-kaggle-snapshot');
const snapshotStatus = document.querySelector('#kaggle-snapshot-status');

async function refreshSnapshot(start = false, followImport = false) {
  snapshotButton.disabled = true;
  try {
    const options = {cache: 'no-store'};
    if (start) {
      snapshotStatus.hidden = false;
      snapshotStatus.textContent = 'Starting local import…';
      options.method = 'POST';
      options.headers = {'X-CSRFToken': snapshotForm.elements.csrfmiddlewaretoken.value};
    }
    const response = await fetch(snapshotForm.action, options);
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || 'Could not check the local Kaggle snapshot.');
    snapshotStatus.hidden = !state.message;
    snapshotStatus.textContent = state.message || '';
    if (state.state === 'running') {
      setTimeout(() => refreshSnapshot(false, true), 2500);
      return;
    }
    if (state.state === 'ready' && (start || followImport) && state.latest_date) {
      date.value = state.latest_date;
      loadMarkets();
    }
  } catch (error) {
    snapshotStatus.hidden = false;
    snapshotStatus.textContent = error.message;
  }
  snapshotButton.disabled = false;
}

snapshotForm?.addEventListener('submit', event => {
  event.preventDefault();
  refreshSnapshot(true);
});
if (snapshotForm) refreshSnapshot();
