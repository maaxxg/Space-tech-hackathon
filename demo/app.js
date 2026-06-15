/* ===========================================================================
   Paris Urban Expansion — Synthetic Preview  (app.js)

   Self-contained Leaflet demo. Loads the BAKED synthetic asset
   (assets/synthetic_growth.json), renders fabricated growth-probability fields
   as an animated heat overlay over a real CARTO basemap, and wires up:
     - timeline play/pause + scrubber with smooth interframe interpolation
     - three-view switcher (GHSL forecast / SAR observation / GHS-WUP 1km)
     - observed-vs-forecast styling pivoted at 2025

   Optional deep-link: ?year=2070&view=sar&play=0

   NOTHING here is model output. The data is fabricated. See README.md.
   =========================================================================== */
(function () {
  'use strict';

  // ----- config ------------------------------------------------------------
  const VIEWS = {
    ghsl: {
      name: 'GHSL forecast',
      sub: 'OUR MODEL · 100m',
      res: '100 m',
      caption: 'Our GHSL-methodology forecast — what optical-satellite urban detection would see at 100 m. Smooth, high-resolution probability surface.',
      pixelated: false,
    },
    sar: {
      name: 'SAR observation',
      sub: 'SENTINEL-1 · COARSE',
      res: '~300 m',
      caption: 'Sentinel-1 SAR observation — a different sensor with a different definition of "urban". Coarser footprint, speckle, and patches that disagree with the optical view by construction.',
      pixelated: true,
    },
    wup: {
      name: 'GHS-WUP-R2025A',
      sub: 'UN / JRC · 1km',
      res: '1 km',
      caption: 'The official UN/JRC/VU/PBL gridded projection at 1 km. Same forecast question, official methodology, much coarser resolution — large blocky cells.',
      pixelated: true,
    },
  };

  const SWATCH = {
    ghsl: 'linear-gradient(135deg,#3a2a55,#e0533a,#ffe08a)',
    sar:  'repeating-linear-gradient(45deg,#2fd3c0 0 5px,#0f141c 5px 10px)',
    wup:  'linear-gradient(135deg,#2a3550,#5a4a8a 50%,#8b7bff)',
  };

  // ----- state -------------------------------------------------------------
  const S = {
    data: null, frames: [], meta: null,
    view: 'ghsl',
    idx: 0,            // float frame index for smooth interpolation
    playing: false,
    speed: 1,          // playback-speed multiplier
    opacity: 0.82,
    uncertaintyOn: true,  // synthetic "confidence widens with horizon" cue
    map: null, overlay: null,
    canvas: null, ctx: null, lut: null,
    lastT: 0,
  };

  // ----- ember/heat colour LUT (256 steps) ---------------------------------
  function buildLUT() {
    const anchors = [
      [0.00,  10, 14, 22],
      [0.16,  40, 30, 70],
      [0.34,  92, 38, 110],
      [0.52, 170, 52, 92],
      [0.70, 224, 83, 58],
      [0.86, 255, 157, 58],
      [1.00, 255, 224, 138],
    ];
    const lut = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let a = anchors[0], b = anchors[anchors.length - 1];
      for (let k = 0; k < anchors.length - 1; k++) {
        if (t >= anchors[k][0] && t <= anchors[k + 1][0]) { a = anchors[k]; b = anchors[k + 1]; break; }
      }
      const span = (b[0] - a[0]) || 1;
      const f = (t - a[0]) / span;
      const sm = f * f * (3 - 2 * f);
      lut[i * 4 + 0] = a[1] + (b[1] - a[1]) * sm;
      lut[i * 4 + 1] = a[2] + (b[2] - a[2]) * sm;
      lut[i * 4 + 2] = a[3] + (b[3] - a[3]) * sm;
      lut[i * 4 + 3] = Math.min(255, Math.max(0, (t - 0.06) / 0.94) * 255);
    }
    return lut;
  }

  // ----- render a (possibly interpolated) field to the overlay canvas ------
  function viewOf(frame, view) { return frame[view]; }

  function renderField() {
    const ctx = S.ctx, lut = S.lut;
    const n = S.frames.length;
    const lo = Math.floor(S.idx) % n;
    const hi = (lo + 1) % n;
    const blend = S.idx - Math.floor(S.idx);

    const fa = viewOf(S.frames[lo], S.view);
    const fb = viewOf(S.frames[hi], S.view);
    const grid = fa.grid;
    const va = fa.values, vb = fb.values;

    if (S.canvas.width !== grid || S.canvas.height !== grid) {
      S.canvas.width = grid; S.canvas.height = grid;
    }
    const img = ctx.createImageData(grid, grid);
    const d = img.data;
    // At the loop seam (hi===0) don't cross-blend into the 1975 frame.
    const useBlend = (hi === 0) ? 0 : blend;
    for (let p = 0; p < va.length; p++) {
      let v = va[p] * (1 - useBlend) + vb[p] * useBlend;  // 0..255
      let idx = v | 0; if (idx > 255) idx = 255; if (idx < 0) idx = 0;
      const o = p * 4, q = idx * 4;
      d[o]     = lut[q];
      d[o + 1] = lut[q + 1];
      d[o + 2] = lut[q + 2];
      d[o + 3] = lut[q + 3];
    }
    ctx.putImageData(img, 0, 0);
    if (S.overlay) S.overlay.setUrl(S.canvas.toDataURL());
  }

  // ----- HUD updates -------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function currentFrame() { return S.frames[Math.round(S.idx) % S.frames.length]; }

  function interpYear() {
    const n = S.frames.length;
    const lo = Math.floor(S.idx) % n, hi = (lo + 1) % n;
    const blend = S.idx - Math.floor(S.idx);
    const ya = S.frames[lo].year, yb = S.frames[hi].year;
    const y = (hi === 0) ? ya : ya + (yb - ya) * blend;
    return Math.round(y);
  }

  // Synthetic forecast uncertainty: 0 in the observed era, rising toward 1 as
  // the horizon extends past the 2025 pivot. Pure illustration — NOT a computed
  // interval. Stands in for the trained model's Phase 5 MC-dropout/ensemble fan.
  function uncertaintyFor(year) {
    if (!S.uncertaintyOn) return 0;
    if (year <= S.meta.pivot_year) return 0;
    const span = (S.meta.year_end - S.meta.pivot_year) || 1;
    return Math.max(0, Math.min(1, (year - S.meta.pivot_year) / span));
  }

  function updateHUD() {
    const year = interpYear();
    const observed = year <= S.meta.pivot_year;
    const fr = currentFrame();

    // --- progressive blur of the future field (uncertainty cue) ---
    const u = uncertaintyFor(year);
    const pane = S.map && S.map.getPane('heatPane');
    if (pane) {
      const blur = u * u * 3.4;   // ease-in, up to ~3.4px at 2100
      pane.style.filter = blur > 0.02 ? `blur(${blur.toFixed(2)}px)` : 'none';
    }

    // --- confidence meter ---
    const conf = Math.round((1 - u) * 100);
    const fill = $('confFill');
    if (fill) {
      fill.style.width = conf + '%';
      const lab = conf > 80 ? 'HIGH' : conf > 55 ? 'MODERATE' : conf > 30 ? 'LOW' : 'SPECULATIVE';
      $('confLabel').textContent = observed ? 'HIGH · observed' : lab;
      $('confPct').textContent = conf + '%';
      $('confMeter').classList.toggle('low', !observed && conf <= 55);
      $('confMeter').classList.toggle('mid', !observed && conf > 55);
    }

    const badge = $('eraBadge');
    badge.className = 'era-badge ' + (observed ? 'observed' : 'forecast');
    $('badgeYear').textContent = year;
    $('badgeState').lastChild.textContent = observed ? 'Observed history' : 'Extrapolated forecast';

    $('forecastFrame').classList.toggle('on', !observed);

    const slider = $('scrub');
    slider.value = S.idx.toFixed(3);
    const pivotFrac = (S.meta.pivot_year - S.meta.year_start) /
                      (S.meta.year_end - S.meta.year_start);
    slider.style.setProperty('--past', (pivotFrac * 100).toFixed(1) + '%');

    $('statArea').innerHTML = (fr.area_fraction * 100).toFixed(1) + '<small>%</small>';
    $('statAdded').innerHTML = '+' + (fr.area_added_fraction * 100).toFixed(1) + '<small>% / 5yr</small>';
    $('statHorizon').innerHTML = (year >= S.meta.pivot_year)
      ? (year - S.meta.pivot_year) + '<small> yr ahead</small>'
      : (S.meta.pivot_year - year) + '<small> yr ago</small>';

    moveSparkCursor(S.idx / (S.frames.length - 1));
  }

  // ----- growth sparkline --------------------------------------------------
  function buildSparkline() {
    const svg = $('spark');
    const W = svg.clientWidth || 300, H = 64;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const xs = S.frames.map((_, i) => i / (S.frames.length - 1) * W);
    const maxA = Math.max(...S.frames.map(f => f.area_added_fraction)) || 1;
    const ys = S.frames.map(f => H - 6 - (f.area_added_fraction / maxA) * (H - 14));

    const pivotIdx = S.frames.findIndex(f => !f.observed);
    let dObs = '', dFc = '';
    S.frames.forEach((f, i) => {
      const cmd = (i === 0 ? 'M' : 'L') + xs[i].toFixed(1) + ',' + ys[i].toFixed(1) + ' ';
      if (i < pivotIdx) dObs += cmd;
      else if (i === pivotIdx) { dObs += cmd; dFc += 'M' + xs[i].toFixed(1) + ',' + ys[i].toFixed(1) + ' '; }
      else dFc += cmd;
    });

    const pivotX = xs[pivotIdx] || W * 0.4;

    // --- uncertainty fan: a band that widens with forecast horizon ---
    let fanBand = '';
    if (S.uncertaintyOn && pivotIdx >= 0) {
      const lastIdx = S.frames.length - 1;
      const denom = (lastIdx - pivotIdx) || 1;
      const upper = [], lower = [];
      for (let i = pivotIdx; i <= lastIdx; i++) {
        const h = (i - pivotIdx) / denom;        // 0 at pivot → 1 at 2100
        const spread = h * h * 16;               // ease-in half-width (px)
        upper.push([xs[i], Math.max(1, ys[i] - spread)]);
        lower.push([xs[i], Math.min(H - 1, ys[i] + spread)]);
      }
      const u = 'M ' + upper.map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' L ');
      const l = ' L ' + lower.reverse().map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' L ');
      fanBand = `<path d="${u}${l} Z" fill="url(#sgFan)" stroke="none"/>`;
    }

    svg.innerHTML = `
      <defs>
        <linearGradient id="sgObs" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="#2fd3c0" stop-opacity=".35"/>
          <stop offset="1" stop-color="#2fd3c0" stop-opacity="0"/>
        </linearGradient>
        <linearGradient id="sgFan" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stop-color="#ff9d3a" stop-opacity=".05"/>
          <stop offset="1" stop-color="#ff7a2f" stop-opacity=".26"/>
        </linearGradient>
      </defs>
      <line x1="${pivotX}" y1="2" x2="${pivotX}" y2="${H - 2}" stroke="#ff7a2f" stroke-width="1" stroke-dasharray="2 3" opacity=".7"/>
      <text x="${pivotX + 4}" y="11" fill="#ffb169" font-family="Space Mono" font-size="8" opacity=".9">2025</text>
      ${fanBand}
      <path d="${dObs} L ${pivotX},${H} L 0,${H} Z" fill="url(#sgObs)" stroke="none"/>
      <path d="${dObs}" fill="none" stroke="#2fd3c0" stroke-width="1.6"/>
      <path d="${dFc}" fill="none" stroke="#ff9d3a" stroke-width="1.6" stroke-dasharray="4 3"/>
      <circle id="sparkCursor" r="3.2" fill="#fff" stroke="#ff7a2f" stroke-width="2"/>
    `;
    S._sparkXY = { xs, ys };
  }
  function moveSparkCursor(frac) {
    const c = $('sparkCursor'); if (!c || !S._sparkXY) return;
    const { xs, ys } = S._sparkXY;
    const fi = frac * (xs.length - 1);
    const lo = Math.floor(fi), hi = Math.min(lo + 1, xs.length - 1), b = fi - lo;
    c.setAttribute('cx', (xs[lo] + (xs[hi] - xs[lo]) * b).toFixed(1));
    c.setAttribute('cy', (ys[lo] + (ys[hi] - ys[lo]) * b).toFixed(1));
  }

  // ----- animation loop ----------------------------------------------------
  function tick(t) {
    if (!S.lastT) S.lastT = t;
    const dt = (t - S.lastT) / 1000;
    S.lastT = t;
    if (S.playing) {
      S.idx += dt * 0.9 * S.speed;          // ~0.9 frames/sec base, cinematic
      if (S.idx >= S.frames.length - 0.001) S.idx = 0; // loop
      renderField();
      updateHUD();
    }
    requestAnimationFrame(tick);
  }

  // ----- view + transport --------------------------------------------------
  function setView(view) {
    S.view = view;
    document.querySelectorAll('.view-opt').forEach(el =>
      el.classList.toggle('active', el.dataset.view === view));
    const cfg = VIEWS[view];
    $('viewCaptionTitle').textContent = cfg.name;
    $('viewCaptionDesc').textContent = cfg.caption;
    const pane = S.map.getPane('heatPane');
    if (pane) pane.classList.toggle('pixelated', cfg.pixelated);
    renderField();
  }

  function setPlaying(p) {
    S.playing = p;
    const btn = $('playBtn');
    btn.innerHTML = p
      ? '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>'
      : '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5.5v13l11-6.5z"/></svg>';
    btn.setAttribute('aria-label', p ? 'Pause' : 'Play');
  }

  function setSpeed(s) {
    S.speed = s;
    document.querySelectorAll('.speed button').forEach(x =>
      x.classList.toggle('active', parseFloat(x.dataset.s) === s));
  }

  function yearToIdx(year) {
    const span = S.meta.year_end - S.meta.year_start;
    const frac = Math.max(0, Math.min(1, (year - S.meta.year_start) / span));
    return frac * (S.frames.length - 1);
  }

  // ----- deep link ---------------------------------------------------------
  function applyDeepLink() {
    const q = new URLSearchParams(location.search);
    if (q.has('view') && VIEWS[q.get('view')]) setView(q.get('view'));
    if (q.has('year')) {
      const y = parseInt(q.get('year'), 10);
      if (!isNaN(y)) { S.idx = yearToIdx(y); renderField(); }
    }
    const play = q.has('play') ? q.get('play') !== '0' : true;
    setPlaying(play);
  }

  // ----- bootstrap ---------------------------------------------------------
  async function init() {
    S.lut = buildLUT();
    S.canvas = document.createElement('canvas');
    S.ctx = S.canvas.getContext('2d', { willReadFrequently: true });

    let payload;
    try {
      const res = await fetch('assets/synthetic_growth.json');
      payload = await res.json();
    } catch (e) {
      $('loaderText').textContent = 'FAILED TO LOAD DATA — serve via http (see README)';
      console.error(e);
      return;
    }
    S.data = payload; S.frames = payload.frames; S.meta = payload.meta;

    // ---- map ----
    const b = S.meta.bounds;
    const bounds = L.latLngBounds(L.latLng(b.sw[0], b.sw[1]), L.latLng(b.ne[0], b.ne[1]));

    const map = L.map('map', {
      center: bounds.getCenter(), zoom: 11,
      zoomControl: true, attributionControl: true, zoomSnap: 0.25,
    });
    S.map = map;
    map.fitBounds(bounds.pad(0.04));

    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png', {
      attribution: '© OpenStreetMap · © CARTO · SYNTHETIC overlay (demo)',
      subdomains: 'abcd', maxZoom: 19,
    }).addTo(map);

    map.createPane('labels'); map.getPane('labels').style.zIndex = 650;
    map.getPane('labels').style.pointerEvents = 'none';
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png', {
      subdomains: 'abcd', pane: 'labels', maxZoom: 19,
    }).addTo(map);

    map.createPane('heatPane');
    const hp = map.getPane('heatPane');
    hp.classList.add('heat-pane'); hp.style.zIndex = 400;

    renderField();
    S.overlay = L.imageOverlay(S.canvas.toDataURL(), bounds, {
      opacity: S.opacity, interactive: false, pane: 'heatPane',
    }).addTo(map);

    // ---- controls ----
    buildViewSwitcher();
    buildTicks();
    buildSparkline();
    setView('ghsl');

    $('playBtn').addEventListener('click', () => setPlaying(!S.playing));
    document.querySelectorAll('.speed button').forEach(btn =>
      btn.addEventListener('click', () => setSpeed(parseFloat(btn.dataset.s))));

    const scrub = $('scrub');
    scrub.min = 0; scrub.max = S.frames.length - 1; scrub.step = 0.001;
    scrub.addEventListener('input', () => {
      setPlaying(false);
      S.idx = parseFloat(scrub.value);
      renderField(); updateHUD();
    });

    $('opacity').addEventListener('input', (e) => {
      S.opacity = parseFloat(e.target.value);
      S.overlay.setOpacity(S.opacity);
    });

    $('uncToggle').addEventListener('change', (e) => {
      S.uncertaintyOn = e.target.checked;
      buildSparkline();
      updateHUD();
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); setPlaying(!S.playing); }
      else if (e.code === 'ArrowRight') { setPlaying(false); S.idx = Math.min(S.frames.length - 1, Math.round(S.idx) + 1); renderField(); updateHUD(); }
      else if (e.code === 'ArrowLeft') { setPlaying(false); S.idx = Math.max(0, Math.round(S.idx) - 1); renderField(); updateHUD(); }
    });

    window.addEventListener('resize', () => buildSparkline());

    applyDeepLink();   // ?year= ?view= ?play=
    updateHUD();
    requestAnimationFrame(tick);

    setTimeout(() => $('loader').classList.add('hide'), 250);
    $('iouVal').textContent = S.meta.sar_ghsl_iou_factoid.toFixed(3);
  }

  function buildViewSwitcher() {
    const wrap = $('viewset');
    wrap.innerHTML = '';
    Object.entries(VIEWS).forEach(([key, cfg]) => {
      const el = document.createElement('div');
      el.className = 'view-opt';
      el.dataset.view = key;
      el.innerHTML = `
        <span class="swatch" style="background:${SWATCH[key]}"></span>
        <span class="vmeta"><span class="name">${cfg.name}</span><span class="sub">${cfg.sub}</span></span>
        <span class="res">${cfg.res}</span>`;
      el.addEventListener('click', () => setView(key));
      wrap.appendChild(el);
    });
  }

  function buildTicks() {
    const rail = $('tickRail');
    rail.innerHTML = '';
    [1975, 2000, 2025, 2050, 2075, 2100].forEach(y => {
      const frac = (y - S.meta.year_start) / (S.meta.year_end - S.meta.year_start);
      const t = document.createElement('div');
      t.className = 'tick' + (y === S.meta.pivot_year ? ' pivot' : '');
      t.style.left = (frac * 100) + '%';
      t.innerHTML = `<div class="mark"></div>${y}`;
      rail.appendChild(t);
    });
  }

  document.addEventListener('DOMContentLoaded', init);
})();
