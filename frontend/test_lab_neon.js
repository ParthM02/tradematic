const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function deferred() { let resolve; const promise = new Promise(r => {resolve = r;}); return {promise, resolve}; }
function response(body) { return {ok:true, json: async () => body}; }
function harness(fetch, version = '') {
  const source = fs.readFileSync('frontend/static/lab.js', 'utf8');
  const code = source.slice(source.indexOf('async function strategyRequest'), source.indexOf("document.querySelector('#script-fee-model')"));
  const elements = {};
  for (const id of ['save-script', 'save-builder', 'builder-save-status', 'builder-name']) elements[id] = {value:'Builder', disabled:false, listeners:{}, addEventListener(name, fn) {this.listeners[name] = fn;}};
  const editor = {value:'draft', dispatchEvent() {}};
  const messages = [];
  const context = {
    document: {querySelector(selector) {return elements[selector.slice(1)];}, querySelectorAll() {return [];}, getElementById() {return {value:'1'};}},
    form: {querySelector() {return {value:'csrf'};}}, scriptEditor: editor,
    scriptMessage: (message, error) => messages.push({message, error}), authorMode() {},
    window: {location:{search:version ? `?version=${version}` : ''}}, URLSearchParams, Event: function Event() {}, fetch, mode:'prediction',
  };
  vm.runInNewContext(code, context);
  return {elements, editor, messages};
}

test('saving blocks duplicate clicks and warns when the draft changes', async () => {
  const pending = deferred(); let writes = 0;
  const h = harness(() => {writes++; return pending.promise;});
  const save = h.elements['save-script'];
  const first = save.listeners.click(); await save.listeners.click();
  assert.equal(writes, 1); h.editor.value = 'newer edits';
  pending.resolve(response({id:'saved', name:'Example', version:1})); await first;
  assert.match(h.messages.at(-1).message, /newer edits are not saved/); assert.equal(save.disabled, false);
});

test('loading never overwrites edits made while the request is pending', async () => {
  const pending = deferred(); const h = harness(() => pending.promise, 'saved');
  h.editor.value = 'changed while loading';
  pending.resolve(response({artifact:{source:'old saved script'}, version:1}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.editor.value, 'changed while loading'); assert.match(h.messages.at(-1).message, /Load cancelled/);
});

test('easy builder generates a script then saves it', async () => {
  const requests = [];
  const h = harness((url, options = {}) => {requests.push({url, options}); return Promise.resolve(response(options.method === 'POST' ? {name:'Builder', version:1} : {source:'generated script'}));});
  await h.elements['save-builder'].listeners.click();
  assert.match(requests[0].url, /strategy_name=Builder/);
  assert.deepEqual(JSON.parse(requests[1].options.body), {source:'generated script'});
  assert.match(h.elements['builder-save-status'].textContent, /Saved Builder/);
});
