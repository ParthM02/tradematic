(() => {
  const container = document.getElementById('orderbooks');
  const template = document.getElementById('orderbook-template');
  const connections = [], books = [];
  const spotSelect = document.getElementById('spot-market');
  const linearSelect = document.getElementById('linear-market');
  const flowGrid = document.getElementById('flow-grid');
  const rti = {history: [], value: NaN, receivedAt: 0, interval: null, ready: false};
  const rtiStatus = document.getElementById('rti-status');
  function canvasContext(canvas) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return null;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio; canvas.height = h * ratio;
    const ctx = canvas.getContext('2d'); ctx.scale(ratio, ratio);
    ctx.font = '11px sans-serif';
    return {ctx, w, h};
  }
  function drawPrice(canvas, selected, average) {
    const c = canvasContext(canvas); if (!c) return;
    const {ctx, w, h} = c, left = 8, right = Math.max(100, w - 165), top = 12, bottom = h - 26;
    ctx.fillStyle = '#98a69e';
    const spot = canvas.id === 'spot-chart';
    if (!spot && !selected.length) { ctx.fillText('Select at least one market', 15, 30); return; }
    const timeline = spot ? rti.history : selected[0].history;
    const averageHistory = timeline.map((sample, index) => {
      const values = selected.map(book => book.history[index]?.mid);
      return {t: sample.t, mid: values.length && values.every(Number.isFinite) ? values.reduce((a, b) => a + b, 0) / values.length : NaN};
    });
    const history = spot ? rti.history : averageHistory;
    const samples = history.filter(p => Number.isFinite(p.mid));
    if (!samples.length) { ctx.fillText(spot ? 'Waiting for CF BRTI…' : 'Waiting for all selected markets…', 15, 30); return; }
    const now = history.at(-1).t, start = Math.min(now - 10000, history[0].t);
    const latest = selected.filter(book => book.ready).map(book => {
      let bid = -Infinity, ask = Infinity;
      for (const price of book.bids.keys()) bid = Math.max(bid, Number(price));
      for (const price of book.asks.keys()) ask = Math.min(ask, Number(price));
      return {book, sample: {mid: (bid + ask) / 2}};
    }).filter(item => Number.isFinite(item.sample.mid));
    if (spot && latest.length === selected.length && selected.length) {
      latest.push({book: {color: '#78baff', short: 'AVG'}, sample: {mid: latest.reduce((sum, item) => sum + item.sample.mid, 0) / latest.length}});
    }
    if (spot && rti.ready && Date.now() - rti.receivedAt < 5000) latest.push({book: {color: '#f3f4a1', short: 'BRTI'}, sample: {mid: rti.value}});
    const mids = samples.map(p => p.mid).concat(latest.map(item => item.sample.mid), averageHistory.filter(p => Number.isFinite(p.mid)).map(p => p.mid));
    let low = Math.min(...mids), high = Math.max(...mids);
    const pad = Math.max(30, (high - low) * 0.3); low -= pad; high += pad;
    const x = t => left + (t - start) / (now - start || 1) * (right - left);
    const y = p => bottom - (p - low) / (high - low) * (bottom - top);
    ctx.save(); ctx.beginPath(); ctx.rect(left, top, right-left, bottom-top); ctx.clip();
    ctx.strokeStyle = '#29332e'; ctx.lineWidth = 1;
    for (let i=0;i<=5;i++) {const py=top+i*(bottom-top)/5;ctx.beginPath();ctx.moveTo(left,py);ctx.lineTo(right,py);ctx.stroke();}
    const bins = new Map();
    for (const book of selected.every(book => book.ready) ? selected : []) {
      const bookBins = new Map();
      for (const [side, levels, descending] of [['bid',book.bids,true], ['ask',book.asks,false]]) {
        const rows = [...levels.entries()].sort((a,b) => descending ? Number(b[0])-Number(a[0]) : Number(a[0])-Number(b[0])).slice(0,200);
        for (const [price, size] of rows) { const band=Math.floor(Number(price)/10)*10; const key=`${side}:${band}`; bookBins.set(key,(bookBins.get(key)||0)+Number(size)); }
      }
      for (const [key, size] of bookBins) bins.set(key, (bins.get(key) || 0) + size);
    }
    const maxima = {bid: 0, ask: 0};
    for (const [key, size] of bins) {
      const [side, band] = key.split(':'), price = Number(band) + 5;
      if (price >= low && price <= high) maxima[side] = Math.max(maxima[side], size / (average ? selected.length : 1));
    }
    for (const [key,size] of bins) {
      const [side, band] = key.split(':'), price = Number(band)+5;
      if (price < low || price > high) continue;
      const value = average ? size / selected.length : size;
      const strength = Math.sqrt(value / maxima[side]);
      ctx.strokeStyle = side === 'bid' ? `rgba(50,255,142,${0.10+0.90*strength})` : `rgba(255,75,85,${0.10+0.90*strength})`;
      ctx.lineWidth = 1 + 2*strength; ctx.beginPath();ctx.moveTo(left,y(price));ctx.lineTo(right,y(price));ctx.stroke();
    }
    const candles = new Map();
    for (const p of history) {
      if (!Number.isFinite(p.mid)) continue;
      const bucket = Math.floor(p.t / 5000) * 5000;
      let candle = candles.get(bucket);
      if (!candle) { candle = {open:p.open ?? p.mid, high:p.mid, low:p.mid, close:p.mid}; candles.set(bucket,candle); }
      candle.high=Math.max(candle.high,p.high ?? p.mid); candle.low=Math.min(candle.low,p.low ?? p.mid); candle.close=p.mid;
    }
    if (spot) {
      ctx.strokeStyle = '#78baff'; ctx.lineWidth = 1.5; ctx.beginPath(); let active = false;
      for (const p of averageHistory) {
        if (!Number.isFinite(p.mid)) { active = false; continue; }
        if (active) ctx.lineTo(x(p.t), y(p.mid)); else { ctx.moveTo(x(p.t), y(p.mid)); active = true; }
      }
      ctx.stroke();
    }
    for (const [t, candle] of candles) {
      const px=x(t+2500), bw=Math.max(2,Math.min(10,(right-left)*4000/(now-start)));
      ctx.strokeStyle = ctx.fillStyle = candle.close >= candle.open ? '#b9f56c' : '#ffb0a3';
      ctx.beginPath();ctx.moveTo(px,y(candle.high));ctx.lineTo(px,y(candle.low));ctx.stroke();
      ctx.fillRect(px-bw/2,Math.min(y(candle.open),y(candle.close)),bw,Math.max(1,Math.abs(y(candle.open)-y(candle.close))));
    }
    ctx.restore(); ctx.fillStyle='#aab7af'; ctx.textAlign='left';
    ctx.fillText(`${average ? 'Average' : 'Total'} peak BTC · bids ${maxima.bid.toFixed(3)} · asks ${maxima.ask.toFixed(3)}`, left + 4, top + 12);
    for(let i=0;i<=5;i++){const price=high-i*(high-low)/5;ctx.fillText(price.toFixed(2),right+5,top+i*(bottom-top)/5+4);}
    const markers = latest.map(item => ({...item, target: y(item.sample.mid)})).sort((a,b)=>a.target-b.target);
    markers.forEach((marker,i) => { marker.labelY = Math.max(top+10+i*15, marker.target); });
    for(let i=markers.length-1;i>=0;i--) markers[i].labelY=Math.min(markers[i].labelY,bottom-4-(markers.length-1-i)*15);
    for (const marker of markers) {
      ctx.strokeStyle=marker.book.color;ctx.fillStyle=marker.book.color;ctx.beginPath();ctx.moveTo(right-7,marker.target);ctx.lineTo(right,marker.target);ctx.lineTo(right+75,marker.labelY);ctx.stroke();
      ctx.fillText(`${marker.book.short} ${marker.sample.mid.toFixed(2)}`,right+78,marker.labelY+4);
    }
    ctx.fillStyle='#aab7af';ctx.fillText(new Date(start).toLocaleTimeString(),left,h-6);ctx.textAlign='right';ctx.fillText(new Date(now).toLocaleTimeString(),right,h-6);ctx.textAlign='left';
  }
  function drawFlow(book) {
    const c=canvasContext(book.flowCanvas); if(!c) return;
    const {ctx,w,h}=c, left=54,right=w-8,top=10,bottom=h-24;
    const data=book.history, valid=data.filter(p=>Number.isFinite(p.bidFlow));
    ctx.fillStyle='#98a69e'; if(!valid.length){ctx.fillText('Waiting for data…',left,30);return;}
    const max=Math.max(0.01,...valid.flatMap(p=>[Math.abs(p.bidFlow),Math.abs(p.askFlow)]));
    ctx.strokeStyle='#39463e';ctx.beginPath();ctx.moveTo(left,(top+bottom)/2);ctx.lineTo(right,(top+bottom)/2);ctx.stroke();
    ctx.fillText(max.toFixed(2),2,top+8);ctx.fillText((-max).toFixed(2),2,bottom);ctx.fillText('BTC/s',2,(top+bottom)/2);
    for(const [key,color] of [['bidFlow','#2a9d8f'],['askFlow','#d66f97']]){
      ctx.strokeStyle=color;ctx.beginPath();let active=false;
      data.forEach((p,i)=>{if(!Number.isFinite(p[key])){active=false;return;}const x=left+i*(right-left)/Math.max(1,data.length-1),y=(top+bottom)/2-p[key]/max*(bottom-top)/2;if(active)ctx.lineTo(x,y);else{ctx.moveTo(x,y);active=true;}});ctx.stroke();
    }
    ctx.fillText(new Date(data[0].t).toLocaleTimeString(),left,h-5);ctx.textAlign='right';ctx.fillText(new Date(data.at(-1).t).toLocaleTimeString(),right,h-5);ctx.textAlign='left';
  }
  function drawCharts() {
    drawPrice(document.getElementById('spot-chart'), books.filter(b => b.category === 'spot' && b.enabled), document.getElementById('spot-average').checked);
    drawPrice(document.getElementById('linear-chart'), books.filter(b => b.category === 'linear' && b.enabled), document.getElementById('linear-average').checked);
    books.forEach(drawFlow);
  }

  let priceDrawPending = false;
  function schedulePriceDraw() {
    if (priceDrawPending) return;
    priceDrawPending = true;
    setTimeout(() => { priceDrawPending = false; drawPrice(document.getElementById('spot-chart'), books.filter(b => b.category === 'spot' && b.enabled), document.getElementById('spot-average').checked); drawPrice(document.getElementById('linear-chart'), books.filter(b => b.category === 'linear' && b.enabled), document.getElementById('linear-average').checked); }, 250);
  }
  function createBook(category, quote, exchange = 'Bybit') {
    const panel = template.content.firstElementChild.cloneNode(true);
    const symbol = category === 'linear' && quote === 'USDC' ? 'BTCPERP' : `BTC${quote}`;
    const topic = `orderbook.200.${symbol}`;
    const bids = new Map(), asks = new Map();
    const status = panel.querySelector('.book-status');
    const spread = panel.querySelector('.book-spread');
    const name = `${exchange} · BTC / ${quote} · ${category === 'spot' ? 'Spot' : 'Perpetual'}`;
    panel.querySelector('.book-summary').textContent = name;
    const index = books.length;
    const card = document.createElement('div'); card.className = 'flow-card';
    const heading = document.createElement('h3'); heading.textContent = name; card.appendChild(heading);
    const flowCanvas = document.createElement('canvas'); flowCanvas.className = 'flow-chart'; flowCanvas.setAttribute('aria-label', `Liquidity flow for ${name}`); card.appendChild(flowCanvas); flowGrid.appendChild(card);
    const colors = ['#6ed5bd','#f3be68','#8dacff','#f394bd','#e6d886'];
    const book = {bids, asks, history: [], bidFlow: 0, askFlow: 0, ready: false, flowCanvas, category, enabled: true, color: colors[index], short: `${exchange === 'Bybit' ? 'BY' : 'CB'}-${quote}`}; books.push(book);
    const label = document.createElement('label'); const checkbox = document.createElement('input'); checkbox.type = 'checkbox'; checkbox.checked = true;
    checkbox.addEventListener('change', () => { book.enabled = checkbox.checked; drawCharts(); });
    label.appendChild(checkbox); const text = document.createElement('span'); text.textContent = name; text.style.color = book.color; label.appendChild(text); (category === 'spot' ? spotSelect : linearSelect).appendChild(label);
    panel.querySelectorAll('.book-price').forEach(cell => { cell.textContent = `Price (${quote})`; });
    container.appendChild(panel);
    let ready = false, socket, retry, heartbeat, stopped = false;

    function renderSide(selector, book, descending) {
      const rows = [...book.entries()].sort((a, b) => descending ? Number(b[0]) - Number(a[0]) : Number(a[0]) - Number(b[0])).slice(0, 200);
      if (!panel.open) return rows;
      panel.querySelector(selector).replaceChildren(...rows.map(([price, size]) => {
        const row = document.createElement('tr');
        for (const value of [price, size]) {
          const cell = document.createElement('td');
          cell.textContent = value;
          row.appendChild(cell);
        }
        return row;
      }));
      return rows;
    }
    function render() {
      const bidRows = renderSide('.book-bids', bids, true);
      const askRows = renderSide('.book-asks', asks, false);
      spread.textContent = bidRows.length && askRows.length ? `Spread ${(Number(askRows[0][0]) - Number(bidRows[0][0])).toFixed(2)} ${quote}` : 'Spread —';
    }
    panel.addEventListener('toggle', render);
    panel.addEventListener('toggle-render', render);
    function update(side, levels, countFlow) {
      for (const [price, size] of levels || []) {
        if (countFlow) {
          const change = Number(size) - Number(side.get(price) || 0);
          if (side === bids) book.bidFlow += change; else book.askFlow += change;
        }
        if (Number(size) === 0) side.delete(price);
        else side.set(price, size);
      }
    }
    function connect() {
      status.textContent = 'Connecting…';
      socket = new WebSocket(exchange === 'Coinbase' ? 'wss://ws-feed.exchange.coinbase.com' : `wss://stream.bybit.com/v5/public/${category}`);
      socket.onopen = () => {
        status.textContent = 'Connected · Waiting for snapshot…';
        socket.send(JSON.stringify(exchange === 'Coinbase' ? {type: 'subscribe', product_ids: ['BTC-USD'], channels: ['level2_batch']} : { op: 'subscribe', args: [topic] }));
        if (exchange !== 'Coinbase') heartbeat = setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ op: 'ping' }));
        }, 20000);
      };
      socket.onmessage = event => {
        let data;
        try { data = JSON.parse(event.data); } catch { return; }
        if (exchange === 'Coinbase') {
          if (data.type === 'error') { status.textContent = `Subscription failed: ${data.message}`; stopped = true; socket.close(); return; }
          if (data.product_id !== 'BTC-USD') return;
          if (data.type === 'snapshot') { bids.clear(); asks.clear(); ready = true; book.ready = true; book.bidFlow = 0; book.askFlow = 0; update(bids, data.bids, false); update(asks, data.asks, false); }
          else if (data.type === 'l2update' && ready) { for (const [side, price, size] of data.changes) update(side === 'buy' ? bids : asks, [[price, size]], true); }
          else return;
          status.textContent = 'Live · Prices and sizes from Coinbase'; schedulePriceDraw(); return;
        }
        if (data.op === 'subscribe' && data.success === false) {
          status.textContent = `Subscription failed: ${data.ret_msg || 'market unavailable'}`;
          stopped = true;
          socket.close();
          return;
        }
        if (data.topic !== topic || !data.data) return;
        if (data.type === 'snapshot') {
          bids.clear(); asks.clear(); ready = true; book.ready = true; book.bidFlow = 0; book.askFlow = 0;
        } else if (data.type !== 'delta' || !ready) return;
        update(bids, data.data.b, data.type === 'delta'); update(asks, data.data.a, data.type === 'delta');
        status.textContent = 'Live · Prices and sizes from Bybit'; schedulePriceDraw();
      };
      socket.onerror = () => socket.close();
      socket.onclose = () => {
        clearInterval(heartbeat);
        ready = false; book.ready = false; book.bidFlow = 0; book.askFlow = 0; bids.clear(); asks.clear(); render();
        if (!stopped) {
          status.textContent = 'Connection lost. Reconnecting…';
          retry = setTimeout(connect, 3000);
        }
      };
    }
    connect();
    return () => {
      stopped = true;
      clearTimeout(retry); clearInterval(heartbeat);
      if (socket) socket.close();
    };
  }
  function connectRti() {
    let socket, retry, stopped = false;
    function connect() {
      rtiStatus.textContent = 'CF BRTI: Connecting…';
      socket = new WebSocket('wss://www.cfbenchmarks.com/ws/v4', ['cfb', 'new-cfbenchmarkscom-website', '756d1ae7-b271-4cd9-9fff-5ac6a7e73d69']);
      socket.onopen = () => {
        rtiStatus.textContent = 'CF BRTI: Connected · Waiting for value…';
        socket.send(JSON.stringify({type: 'subscribe', id: 'BRTI', stream: 'value', maxResolution: 'PER_200MS'}));
      };
      socket.onmessage = event => {
        let data; try { data = JSON.parse(event.data); } catch { return; }
        if (data.type !== 'value' || (data.id && data.id !== 'BRTI')) return;
        if ((typeof data.value !== 'number' && typeof data.value !== 'string') || data.value === '') return;
        const value = Number(data.value); if (!Number.isFinite(value) || value <= 0) return;
        rti.value = value; rti.receivedAt = Date.now(); rti.ready = true;
        if (!rti.interval) rti.interval = {open: value, high: value, low: value};
        rti.interval.high = Math.max(rti.interval.high, value); rti.interval.low = Math.min(rti.interval.low, value);
        rtiStatus.textContent = 'CF BRTI: Live'; schedulePriceDraw();
      };
      socket.onerror = () => socket.close();
      socket.onclose = () => {
        rti.ready = false; rti.value = NaN; rti.interval = null;
        if (!stopped) { rtiStatus.textContent = 'CF BRTI: Disconnected · Reconnecting…'; retry = setTimeout(connect, 3000); }
      };
    }
    connect();
    return () => { stopped = true; clearTimeout(retry); socket.close(); };
  }
  connections.push(connectRti());
  for (const category of ['spot', 'linear']) {
    for (const quote of ['USDT', 'USDC']) connections.push(createBook(category, quote));
  }
  connections.push(createBook('spot', 'USD', 'Coinbase'));
  const timer = setInterval(() => {
    const t = Date.now();
    const liveRti = rti.ready && t - rti.receivedAt < 5000;
    if (rti.ready && !liveRti) rtiStatus.textContent = 'CF BRTI: Waiting for fresh data…';
    const interval = rti.interval;
    rti.history.push({t, mid: liveRti ? rti.value : NaN, open: liveRti && interval ? interval.open : undefined, high: liveRti && interval ? interval.high : undefined, low: liveRti && interval ? interval.low : undefined});
    if (rti.history.length > 300) rti.history.shift();
    rti.interval = null;
    for (const b of books) {
      const bidLevels = [...b.bids.entries()].sort((a, c) => Number(c[0])-Number(a[0])).slice(0, 200);
      const askLevels = [...b.asks.entries()].sort((a, c) => Number(a[0])-Number(c[0])).slice(0, 200);
      const bid = bidLevels.length ? Number(bidLevels[0][0]) : NaN;
      const ask = askLevels.length ? Number(askLevels[0][0]) : NaN;
      const valid = b.ready && Number.isFinite(bid) && Number.isFinite(ask);
      const bins = new Map();
      for (const [levels, side] of [[bidLevels, 'bid'], [askLevels, 'ask']]) for (const [price, size] of levels) {
        const band = Math.floor(Number(price) / 10) * 10, key = `${side}:${band}`;
        bins.set(key, (bins.get(key) || 0) + Number(size));
      }
      const depth = [...bins].map(([key, size]) => {const [side, price] = key.split(':'); return [Number(price), side, size];});
      b.history.push({t, mid: valid ? (bid + ask) / 2 : NaN, bidFlow: valid ? b.bidFlow : NaN, askFlow: valid ? b.askFlow : NaN, depth});
      if (b.history.length > 300) b.history.shift();
      b.bidFlow = 0; b.askFlow = 0;
    }
    drawCharts();
    for (const panel of container.children) panel.dispatchEvent(new Event('toggle-render'));
  }, 1000);
  document.getElementById('spot-average').addEventListener('change', drawCharts);
  document.getElementById('linear-average').addEventListener('change', drawCharts);
  window.addEventListener('resize', drawCharts);
  window.addEventListener('pagehide', () => clearInterval(timer));
  window.addEventListener('pagehide', () => connections.forEach(stop => stop()));
  window.addEventListener('pageshow', event => { if (event.persisted) window.location.reload(); });
})();
