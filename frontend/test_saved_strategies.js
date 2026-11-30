const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function element() { return {children:[], listeners:{}, textContent:'', disabled:false, hidden:false, append(...items){this.children.push(...items);}, replaceChildren(...items){this.children = items;}, addEventListener(name,fn){this.listeners[name]=fn;}}; }
function deferred() { let resolve; const promise = new Promise(r => {resolve = r;}); return {promise, resolve}; }
function response(data) { return {ok:true, json:async () => data}; }
test('library distinguishes requested and confirmed states and serializes assignment actions', async () => {
  const elements = Object.fromEntries(['saved-rows','saved-message','saved-current','saved-reported','pause-strategy','more-strategies','refresh-strategies'].map(id => [id,element()]));
  const pending = deferred(); let writes = 0;
  const state = {requested:{enabled:true, generation:2, version_id:'one', name:'Alpha', version:1}, reported:{state:'loaded', generation:1, version_id:'old'}};
  const fetch = async (url, options = {}) => {
    if (options.method === 'POST') {writes++; return pending.promise;}
    return response(url.includes('versions') ? {versions:[{id:'one', name:'Alpha', version:1, created_at:'2026-01-01T00:00:00Z'}, {id:'two', name:'Beta', version:1, created_at:'2026-01-01T00:00:00Z'}], next_offset:null} : state);
  };
  const document = {querySelector(s) {return s.startsWith('#') ? elements[s.slice(1)] : {value:'csrf'};}, createElement(){return element();}};
  vm.runInNewContext(fs.readFileSync('frontend/static/saved_strategies.js','utf8'), {document, fetch, Date, Set, JSON, encodeURIComponent});
  await new Promise(resolve => setImmediate(resolve));
  assert.match(elements['saved-reported'].textContent, /Waiting for the Pi/);
  const enable = elements['saved-rows'].children[1].children[1].children[1];
  const first = enable.listeners.click();
  await elements['pause-strategy'].listeners.click();
  assert.equal(writes,1);
  pending.resolve(response({enabled:true})); await first;
  assert.equal(elements['saved-rows'].children.length,2);
});
