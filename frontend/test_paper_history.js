const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
function node() { return {children:[], listeners:{}, textContent:'', hidden:false, disabled:false, append(x){this.children.push(x);}, replaceChildren(){this.children=[];}, addEventListener(k,f){this.listeners[k]=f;}}; }
function setup(fetch) {
  const ids = ['paper-history-rows','paper-history-message','paper-history-table','paper-history-more','refresh-runner'];
  const elements = Object.fromEntries(ids.map(id => [id,node()]));
  vm.runInNewContext(fs.readFileSync('frontend/static/paper_history.js','utf8'), {document:{getElementById: id => elements[id], createElement: node}, fetch, setInterval(){}, Date, Number, Math});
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
test('reports history errors without displaying stale rows', async () => {
  const els = setup(async () => ({ok:false,json:async () => ({error:'Database unavailable'})}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(els['paper-history-message'].textContent,'Database unavailable');
  assert.equal(els['paper-history-table'].hidden,true);
});
