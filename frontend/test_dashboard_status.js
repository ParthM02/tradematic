const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function render(data) {
  const template = fs.readFileSync('frontend/templates/dashboard.html', 'utf8');
  const script = template.split('<script>')[1].split('</script>')[0];
  const elements = {};
  const document = {getElementById(id) {return elements[id] ||= {textContent:'', disabled:false, addEventListener(name, fn) {this[name] = fn;}};}};
  vm.runInNewContext(script, {
    document,
    fetch: async () => ({ok:true, json:async () => data}),
    setInterval() {},
  });
  await new Promise(resolve => setImmediate(resolve));
  return elements;
}

test('failed validation is not presented as confirmation', async () => {
  const nodes = await render({database:'postgresql', requested:{enabled:true, generation:1, name:'Test', version:1}, reported:{state:'error', generation:1}});
  assert.equal(nodes['runner-detail'].textContent, 'Paper strategy paused');
  assert.equal(nodes['connection-badge'].textContent, 'AWAITING CONNECTION');
});

test('refresh reads the latest reported status without requesting a Pi poll', async () => {
  const template = fs.readFileSync('frontend/templates/dashboard.html', 'utf8');
  const script = template.split('<script>')[1].split('</script>')[0];
  const elements = {};
  const document = {getElementById(id) {return elements[id] ||= {textContent:'', disabled:false, addEventListener(name, fn) {this[name] = fn;}};}};
  let calls = 0;
  vm.runInNewContext(script, {
    document,
    fetch: async (url, options) => { calls++; assert.equal(url, '/api/runner/status/'); assert.equal(options.cache, 'no-store'); return {ok:true, json:async () => ({database:'postgresql', reported:{state:calls === 1 ? 'paused' : 'loaded'}})}; },
    setInterval() {},
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(elements['device-metric'].textContent, 'paused');
  await elements['refresh-runner'].click();
  assert.equal(elements['device-metric'].textContent, 'loaded');
  assert.equal(elements['refresh-runner'].disabled, false);
  assert.equal(calls, 2);
});

test('stale or mismatched runner never appears confirmed', async () => {
  const request = {enabled:true, generation:2, name:'Test', version:2};
  const stale = await render({database:'postgresql', requested:request, reported:{state:'unknown', generation:2}});
  assert.equal(stale['runner-detail'].textContent, 'Pi status is stale or unavailable');
  const mismatch = await render({database:'postgresql', requested:request, reported:{state:'loaded', generation:2, name:'Test', version:1}});
  assert.equal(mismatch['runner-detail'].textContent, 'Awaiting Pi confirmation');
});
