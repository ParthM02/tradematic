const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
function node() { return {children:[], listeners:{}, textContent:'', hidden:false, disabled:false, append(x){this.children.push(x);}, replaceChildren(){this.children=[];}, addEventListener(k,f){this.listeners[k]=f;}}; }
function setup(fetch, confirm = () => true, initialMode = 'paper') {
  const ids = ['paper-history-rows','paper-history-message','paper-history-table','paper-history-more','paper-history-clear','paper-history-confirmation','refresh-runner'];
  const elements = Object.fromEntries(ids.map(id => [id,node()]));
  elements['paper-history-confirmation'].elements = {namedItem: () => ({value:'csrf'})};
  const document = node();
  document.getElementById = id => elements[id];
  document.createElement = node;
  elements.setMode = detail => document.listeners['dashboard:mode']({detail});
  vm.runInNewContext(fs.readFileSync('frontend/static/paper_history.js','utf8'), {document, fetch, window:{confirm}, refreshRunnerStatus(){ elements.setMode('paper'); }, Date, Number, Math});
  elements.setMode(initialMode);
  return elements;
}
const response = data => ({ok:true, json:async () => data});
test('shows saved settled orders and loads subsequent pages', async () => {
  const order = {ticker:'KXBTC15M-T', strategy:'Test · v1', side:'yes', quantity:1, status:'settled', type:'limit', limit:0.6, fill_price:0.5, submitted_at:1000, filled_at:1001, outcome:'no', realized_pnl:'-0.51'};
  const els = setup(async url => response(url.includes('offset=25') ? {orders:[{...order,ticker:'SECOND'}],next_offset:null} : {orders:[order],next_offset:25}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(els['paper-history-table'].hidden,false);
  assert.equal(els['paper-history-rows'].children[0].children[1].textContent, 'KXBTC15M-T');
  assert.equal(els['paper-history-rows'].children[0].children[6].textContent, '−$0.51');
  assert.equal(els['paper-history-more'].hidden,false);
  await els['paper-history-more'].listeners.click();
  assert.equal(els['paper-history-rows'].children.length,2);
  assert.equal(els['paper-history-more'].hidden,true);
});
test('loads paper history only while the Dashboard is in paper mode', async () => {
  const urls = [];
  const els = setup(async url => {
    urls.push(url);
    return response({orders:[], next_offset:null});
  }, () => true, 'live');
  assert.deepEqual(urls, []);
  els.setMode('paper');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(urls, ['/api/paper/orders/?offset=0']);
  els.setMode('live');
  assert.equal(els['paper-history-clear'].disabled, true);
  await els['paper-history-more'].listeners.click();
  assert.equal(urls.length, 1);
});
test('clear sends a confirmed CSRF-protected POST and reloads history', async () => {
  const writes = [];
  const order = {ticker:'KXBTC15M-T', side:'yes', status:'expired', quantity:1, realized_pnl:null};
  let confirmed = false;
  const els = setup(async (url, options) => {
    if (options.method === 'POST') {
      assert.equal(url, '/api/paper/orders/clear/');
      assert.equal(options.headers['X-CSRFToken'], 'csrf');
      writes.push(url);
      return response({cleared_orders:1});
    }
    return response({orders:writes.length ? [] : [order], next_offset:null, updated_at:"2026-11-30T00:00:00Z"});
  }, () => confirmed);
  await new Promise(resolve => setImmediate(resolve));
  await els['paper-history-clear'].listeners.click();
  assert.equal(writes.length, 0);
  confirmed = true;
  await els['paper-history-clear'].listeners.click();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(writes.length, 1);
  assert.equal(els['paper-history-table'].hidden, true);
});
test('reports history errors without displaying stale rows', async () => {
  const els = setup(async () => ({ok:false,json:async () => ({error:'Database unavailable'})}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(els['paper-history-message'].textContent,'Database unavailable');
  assert.equal(els['paper-history-table'].hidden,true);
});
