async function requestBrokerRefresh(token, feedback) {
  const endpoint = '/api/broker/reconciliation/refresh/';
  async function fetchState(options) {
    const response = await fetch(endpoint, {cache: 'no-store', ...options});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not refresh Webull reconciliation.');
    return data;
  }

  feedback.textContent = 'Waiting for the Pi to reconcile with Webull…';
  let state = await fetchState({method: 'POST', headers: {'X-CSRFToken': token}});
  for (let attempt = 0; state.pending && attempt < 30; attempt++) {
    await new Promise(resolve => setTimeout(resolve, 1500));
    state = await fetchState();
  }
  if (state.pending) {
    feedback.textContent = 'Webull reconciliation is still queued on the Pi.';
  } else if (state.status === 'failed') {
    feedback.textContent = 'Webull reconciliation failed. See the reconciliation page for details.';
  } else {
    feedback.textContent = 'Webull reconciliation updated.';
  }
  return state;
}
