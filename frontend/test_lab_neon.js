const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return {promise, resolve};
}

function harness(fetch) {
  const source = fs.readFileSync('frontend/static/lab.js', 'utf8');
  const code = source.slice(source.indexOf("const savedStrategy ="), source.indexOf("document.querySelector('#script-fee-model')"));
  const elements = {};
  for (const id of ['saved-strategy', 'more-saved', 'save-script', 'load-script', 'activate-script', 'deactivate-script']) {
    elements[id] = {value:'', disabled:false, hidden:false, options:[], listeners:{}, addEventListener(name, fn) {this.listeners[name] = fn;}, replaceChildren(...options) {this.value = ''; this.options = options;}, add(option) {this.options.push(option);}};
  }
  const editor = {value:'draft', dispatchEvent() {}};
  const messages = [];
  const context = {
    document: {querySelector(selector) {return elements[selector.slice(1)];}},
    form: {querySelector() {return {value:'csrf'};}},
    scriptEditor: editor,
    scriptMessage: (message, error) => messages.push({message, error}),
    window: {confirm: () => true},
    Option: function Option(label, value) {this.label = label; this.value = value;},
    Event: function Event() {},
    fetch,
  };
  vm.runInNewContext(code, context);
  return {elements, editor, messages};
}

function response(body) { return {ok:true, json: async () => body}; }

test('saving blocks duplicate clicks and warns when the draft changes', async () => {
  const pending = deferred();
  let writes = 0;
  const h = harness((url, options = {}) => {
    if (options.method === 'POST') { writes++; return pending.promise; }
    return Promise.resolve(response({versions:[], next_offset:null}));
  });
  const save = h.elements['save-script'];
  const first = save.listeners.click();
  await save.listeners.click();
  assert.equal(writes, 1);
  h.editor.value = 'newer edits';
  pending.resolve(response({id:'saved', name:'Example', version:1}));
  await first;
  assert.match(h.messages.at(-1).message, /newer edits are not saved/);
  assert.equal(save.disabled, false);
});

test('loading never overwrites changes made while the request is pending', async () => {
  const pending = deferred();
  const h = harness(url => url.includes('/versions/?') ? Promise.resolve(response({versions:[], next_offset:null})) : pending.promise);
  await Promise.resolve();
  h.elements['saved-strategy'].value = 'saved';
  const loading = h.elements['load-script'].listeners.click();
  h.editor.value = 'changed while loading';
  pending.resolve(response({artifact:{source:'old saved script'}, version:1}));
  await loading;
  assert.equal(h.editor.value, 'changed while loading');
  assert.match(h.messages.at(-1).message, /Load cancelled/);
});

test('activation and pause requests cannot race from rapid clicks', async () => {
  const pending = deferred();
  let writes = 0;
  const h = harness((url, options = {}) => {
    if (options.method === 'POST') { writes++; return pending.promise; }
    return Promise.resolve(response({versions:[], next_offset:null}));
  });
  await Promise.resolve();
  h.elements['saved-strategy'].value = 'saved';
  const first = h.elements['activate-script'].listeners.click();
  await h.elements['deactivate-script'].listeners.click();
  assert.equal(writes, 1);
  pending.resolve(response({generation:1}));
  await first;
  assert.equal(h.elements['deactivate-script'].disabled, false);
});

test('older strategy versions remain accessible on later pages', async () => {
  const h = harness(url => Promise.resolve(response(url.includes('offset=100')
    ? {versions:[{id:'older', name:'Example', version:1}], next_offset:null}
    : {versions:[{id:'newer', name:'Example', version:2}], next_offset:100})));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(h.elements['more-saved'].hidden, false);
  await h.elements['more-saved'].listeners.click();
  assert.deepEqual(Array.from(h.elements['saved-strategy'].options, option => option.value), ['', 'newer', 'older']);
  assert.equal(h.elements['more-saved'].hidden, true);
});
