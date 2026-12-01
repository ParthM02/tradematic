const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

async function render(data, fetchStatus = async () => ({ok:true, json:async () => data})) {
  const template = fs.readFileSync('frontend/templates/dashboard.html', 'utf8');
  const script = template.split('<script>')[1].split('</script>')[0];
  const elements = {};
  function element() {
    return {
      children: [], dataset:{}, textContent:'', disabled:false,
      addEventListener(name, fn) {this[name] = fn;},
      setAttribute() {},
      append(value) {this.children.push(value);},
      replaceChildren() {this.children = [];},
    };
  }
  const document = {
    getElementById(id) {return elements[id] ||= element();}, createElement: element,
    querySelectorAll() {return [];}, dispatchEvent() {},
  };
  elements['paper-history-confirmation'] = {elements:{namedItem: () => ({value:'token'})}};
  const context = vm.createContext({
    document,
    fetch: fetchStatus,
    CustomEvent: function () {},
    setInterval() {},
    setTimeout(callback) {callback();},
  });
  vm.runInContext(fs.readFileSync('frontend/static/broker_refresh.js', 'utf8'), context);
  vm.runInContext(script, context);
  await new Promise(resolve => setImmediate(resolve));
  return elements;
}

test('portfolio displays available cash, position cost and realized strategy results', async () => {
  const nodes = await render({database:'postgresql', paper:{
    cash:'97.21', realized_pnl:'-0.70', fills:3, open_contracts:2,
    portfolio:{
      reserved_cash:'0.61', available_cash:'96.60',
      positions:[{ticker:'BTC', side:'yes', quantity:2, average_cost:'0.51', cost_basis:'1.02'}],
      strategies:[{strategy:'Test · v1', fills:3, settled:1, realized_pnl:'-0.70'}],
    },
  }});
  assert.equal(nodes['paper-portfolio-data'].hidden, false);
  assert.equal(nodes['portfolio-available'].textContent, '$96.60');
  assert.deepEqual(nodes['portfolio-positions'].children[0].children.map(cell => cell.textContent),
    ['BTC', 'YES', 2, '51.00¢', '$1.02']);
  assert.equal(nodes['portfolio-strategies'].children[0].children[3].textContent, '-$0.70');
});

test('live Dashboard displays strategy P&L and lists cash credits separately', async () => {
  const nodes = await render({requested:{mode:'live'}, live_activity:{
    realized_pnl:'-0.45', net_realized_pnl:'-0.53', missing_fee_orders:0,
    filled_contracts:4, open_contracts:'1.25', working_orders:0,
    orders:[{submitted_at:'2026-12-01T03:55:06Z', ticker:'ETH', strategy_name:'Test',
      strategy_version:2, side:'no', status:'FILLED', filled_quantity:1, quantity:1,
      filled_price:'0.77', settled_at:'2026-12-01T04:00:05Z', settlement_outcome:'yes',
      realized_pnl:'-0.77'}],
    settlements:[{occurred_at:'2026-12-01T04:15:06Z', ticker:'BTC', amount:'4.00'}],
  }});
  assert.equal(nodes['live-realized-pnl'].textContent, '-$0.45');
  assert.equal(nodes['live-net-realized-pnl'].textContent, '-$0.53');
  assert.equal(nodes['live-open-contracts'].textContent, '1.25');
  assert.equal(nodes['live-working-orders'].textContent, '0');
  assert.equal(nodes['live-orders'].children[0].children[7].textContent, '-$0.77');
  assert.equal(nodes['live-settlements'].children[0].children[2].textContent, '$4.00');
});

test('dashboard pause posts the request and waits for the Pi to confirm its generation', async () => {
  let requested = {enabled:true, generation:3, name:'Test', version:1};
  let reported = {state:'loaded', generation:3, name:'Test', version:1};
  let writes = 0;
  const nodes = await render(null, async (url, options) => {
    if (url === '/api/strategy/assignment/') {
      writes++;
      assert.equal(options.method, 'POST');
      assert.equal(options.headers['X-CSRFToken'], 'token');
      assert.deepEqual(JSON.parse(options.body), {enabled:false});
      requested = {enabled:false, generation:4};
    }
    return {ok:true, json:async () => ({database:'postgresql', requested, reported})};
  });
  nodes['paper-history-confirmation'] = {elements:{namedItem: () => ({value:'token'})}};
  await nodes['pause-dashboard-strategy'].click();
  await nodes['pause-dashboard-strategy'].click();
  assert.equal(writes, 1);
  assert.equal(nodes['pause-dashboard-strategy'].disabled, true);
  assert.match(nodes['pause-strategy-feedback'].textContent, /awaiting Pi confirmation/);
  reported = {state:'paused', generation:4};
  await nodes['refresh-runner'].click();
  assert.equal(nodes['pause-strategy-feedback'].textContent, 'Pause confirmed by Pi');
});

test('failed validation is not presented as confirmation', async () => {
  const nodes = await render({database:'postgresql', requested:{enabled:true, generation:1, name:'Test', version:1}, reported:{state:'error', generation:1}});
  assert.equal(nodes['runner-detail'].textContent, 'Paper strategy paused');
  assert.equal(nodes['connection-badge'].textContent, 'AWAITING CONNECTION');
});

test('manual refresh requests a broker observation and waits for completion', async () => {
  const calls = [];
  let completed = false;
  const elements = await render(null, async (url, options) => {
    calls.push([url, options.method || 'GET']);
    assert.equal(options.cache, 'no-store');
    if (url === '/api/runner/status/?dashboard=1') {
      return {ok:true, json:async () => ({database:'postgresql', reported:{state:completed ? 'loaded' : 'paused'}})};
    }
    if (options.method === 'POST') {
      assert.equal(options.headers['X-CSRFToken'], 'token');
      return {ok:true, json:async () => ({pending:true})};
    }
    completed = true;
    return {ok:true, json:async () => ({pending:false,status:'needs_review'})};
  });
  assert.equal(elements['device-metric'].textContent, 'paused');
  await elements['refresh-runner'].click();
  assert.equal(elements['device-metric'].textContent, 'loaded');
  assert.equal(elements['refresh-runner'].disabled, false);
  assert.equal(elements['broker-refresh-feedback'].textContent, 'Webull reconciliation updated.');
  assert.deepEqual(calls, [
    ['/api/runner/status/?dashboard=1', 'GET'],
    ['/api/runner/status/?dashboard=1', 'GET'],
    ['/api/broker/reconciliation/refresh/', 'POST'],
    ['/api/broker/reconciliation/refresh/', 'GET'],
    ['/api/runner/status/?dashboard=1', 'GET'],
  ]);
});

test('stale or mismatched runner never appears confirmed', async () => {
  const request = {enabled:true, generation:2, name:'Test', version:2, version_id:'version-2'};
  const stale = await render({database:'postgresql', requested:request, reported:{state:'unknown', generation:2}});
  assert.equal(stale['runner-detail'].textContent, 'Pi status is stale or unavailable');
  const mismatch = await render({database:'postgresql', requested:request, reported:{state:'loaded', generation:2, name:'Test', version:1, version_id:'version-1'}});
  assert.equal(mismatch['runner-detail'].textContent, 'Awaiting Pi confirmation');
});
