(() => {
  const rows = document.getElementById('paper-history-rows');
  const message = document.getElementById('paper-history-message');
  const table = document.getElementById('paper-history-table');
  const more = document.getElementById('paper-history-more');
  const clear = document.getElementById('paper-history-clear');
  let generation = 0, nextOffset = null, loading = false, shown = 0;
  let active = false;
  const statuses = {pending: 'Pending', filled: 'Filled · open', settled: 'Settled', expired: 'Expired', unfilled: 'Unfilled'};
  function stamp(value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    const date = new Date(value * 1000);
    return Number.isNaN(date.getTime()) ? '—' : date.toISOString().slice(0, 19).replace('T', ' ');
  }
  function cell(row, text, subtext) {
    const td = document.createElement('td');
    td.textContent = text;
    if (subtext) { const sub = document.createElement('small'); sub.textContent = subtext; td.append(sub); }
    row.append(td);
  }
  function append(order) {
    const row = document.createElement('tr');
    cell(row, stamp(order.submitted_at));
    cell(row, order.ticker, order.strategy || 'Strategy unavailable');
    const limit = order.type === 'limit' && Number.isFinite(Number(order.limit)) ? ` · limit ${(Number(order.limit) * 100).toFixed(1)}¢` : order.type === 'market' ? ' · market' : '';
    cell(row, `${order.side.toUpperCase()} · ${order.quantity}`, limit.trim());
    cell(row, statuses[order.status] || order.status);
    cell(row, order.fill_price === null || order.fill_price === undefined ? '—' : `${(Number(order.fill_price) * 100).toFixed(1)}¢`, order.filled_at ? `Filled ${stamp(Number(order.filled_at))} UTC` : '');
    cell(row, order.outcome ? order.outcome.toUpperCase() : '—');
    const pnl = order.realized_pnl === null ? '—' : `${Number(order.realized_pnl) < 0 ? '−' : '+'}$${Math.abs(Number(order.realized_pnl)).toFixed(2)}`;
    cell(row, pnl);
    rows.append(row);
  }
  async function fetchPage(offset, requestGeneration) {
    const response = await fetch(`/api/paper/orders/?offset=${offset}`, {cache:'no-store'});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Paper history is unavailable.');
    if (requestGeneration !== generation) return;
    if (offset === 0) {
      rows.replaceChildren();
      shown = 0;
      if (clear) clear.disabled = !data.updated_at;
    }
    for (const order of data.orders) { append(order); shown++; }
    nextOffset = data.next_offset;
    table.hidden = shown === 0;
    more.hidden = nextOffset === null;
    message.textContent = shown ? `${shown} order${shown === 1 ? '' : 's'} shown · newest first` : 'No paper orders to show.';
  }
  async function refresh() {
    if (!active) return;
    const requestGeneration = ++generation;
    loading = true; more.disabled = true; if (clear) clear.disabled = true; message.textContent = 'Loading paper history…';
    try { await fetchPage(0, requestGeneration); }
    catch (error) { if (requestGeneration === generation) { table.hidden = true; more.hidden = true; message.textContent = error.message; } }
    finally { if (requestGeneration === generation) { loading = false; more.disabled = false; } }
  }
  more.addEventListener('click', async () => {
    if (!active || loading || nextOffset === null) return;
    const requestGeneration = generation, offset = nextOffset;
    loading = true; more.disabled = true;
    try { await fetchPage(offset, requestGeneration); }
    catch (error) { if (requestGeneration === generation) message.textContent = error.message; }
    finally { if (requestGeneration === generation) { loading = false; more.disabled = false; } }
  });
  clear?.addEventListener('click', async () => {
    if (!active || clear.disabled || loading) return;
    if (!window.confirm('Reset the paper account? This permanently deletes all paper history, pending orders, and open positions from Neon and restores starting cash. An enabled strategy can start placing new paper orders immediately.')) return;
    clear.disabled = true;
    more.disabled = true;
    loading = true;
    const requestGeneration = generation;
    message.textContent = 'Clearing paper history…';
    try {
      const form = document.getElementById('paper-history-confirmation');
      const token = form.elements.namedItem('csrfmiddlewaretoken').value;
      const response = await fetch('/api/paper/orders/clear/', {
        method: 'POST',
        headers: {'X-CSRFToken': token},
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Could not clear paper history.');
      await refreshRunnerStatus();
      if (requestGeneration === generation) await refresh();
    } catch (error) {
      if (requestGeneration === generation) {
        message.textContent = error.message;
        clear.disabled = false;
      }
    } finally {
      if (requestGeneration === generation) {
        loading = false;
        more.disabled = false;
      }
    }
  });
  document.addEventListener('dashboard:mode', event => {
    active = event.detail === 'paper';
    if (active) {
      refresh();
    } else {
      generation++;
      loading = false;
      nextOffset = null;
      if (clear) clear.disabled = true;
    }
  });
})();
