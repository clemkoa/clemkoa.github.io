// Interactive backpropagation figures: a 2-2-1 network with sigmoid units,
// trained on a single example with squared error. No dependencies.
//
// Each <div class="bp-figure" data-mode="..."> gets its own network:
//   forward  : the forward pass, layer by layer; drag weights / inputs and watch the output change
//   backward : starting from a computed forward pass, the backward pass layer by layer, then one update
//   train    : repeat forward + backward + update, with the loss over time
//   frozen   : the backward figure with the output layer (v₁, v₂) frozen
//
// The forward and backward figures move along a timeline of steps (`pos`):
//   forward  : 0 inputs · 1 hidden layer · 2 output · 3 loss
//   backward : 0 forward done · 1 output δ · 2 output weights + hidden δ · 3 first layer weights · 4 update
//              (the frozen figure uses the same steps)
// A step animates `pos` from one integer to the next.
(function () {
  'use strict';

  const SVGNS = 'http://www.w3.org/2000/svg';
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const ease = (s) => (s < 0.5 ? 2 * s * s : 1 - Math.pow(-2 * s + 2, 2) / 2);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  // w_ij goes from input i to hidden unit j. v_j goes from hidden unit j to the output.
  const INITIAL = { w11: 0.4, w12: 0.2, w21: -0.3, w22: 0.6, v1: 0.5, v2: -0.4 };
  const KEYS = ['w11', 'w12', 'w21', 'w22', 'v1', 'v2'];
  const NAME = { w11: 'w₁₁', w12: 'w₁₂', w21: 'w₂₁', w22: 'w₂₂', v1: 'v₁', v2: 'v₂' };
  const SUB = ['', '₁', '₂'];

  const POS = { x1: [80, 110], x2: [80, 250], h1: [320, 110], h2: [320, 250], y: [560, 180], L: [690, 180] };
  const EDGES = [
    { k: 'w11', a: 'x1', b: 'h1', f: 0.62, layer: 1 },
    { k: 'w12', a: 'x1', b: 'h2', f: 0.3, layer: 1 },
    { k: 'w21', a: 'x2', b: 'h1', f: 0.3, layer: 1 },
    { k: 'w22', a: 'x2', b: 'h2', f: 0.62, layer: 1 },
    { k: 'v1', a: 'h1', b: 'y', f: 0.5, layer: 2 },
    { k: 'v2', a: 'h2', b: 'y', f: 0.5, layer: 2 },
  ];

  const COLOR = { pos: '#2f7bbf', neg: '#d9572b', grad: '#e09a16', ink: '#222', muted: '#888', ok: '#2e9e5b', frozen: '#6b8aa8' };

  // Milliseconds per step of the timeline.
  const RUN_MS = 1100; // when playing the whole pass
  const TRAIN_STEPS = 40; // the Train button pauses after this many steps
  const STEP_MS = 800; // when stepping one layer at a time

  const MODES = {
    forward: { max: 3, sliders: ['x1', 'x2', 't'], panel: false, chart: false, select: false },
    backward: { max: 4, sliders: ['lr'], panel: true, chart: false, select: true },
    train: { max: 0, sliders: ['lr'], panel: false, chart: true, select: false },
    frozen: { max: 4, sliders: ['lr'], panel: true, chart: false, select: true, freeze: true },
  };

  // Forward and backward pass, written out by hand so every number can be shown.
  function run(p, x, t) {
    const z1 = p.w11 * x[0] + p.w21 * x[1];
    const z2 = p.w12 * x[0] + p.w22 * x[1];
    const h1 = sigmoid(z1);
    const h2 = sigmoid(z2);
    const zo = p.v1 * h1 + p.v2 * h2;
    const y = sigmoid(zo);
    const L = 0.5 * (y - t) * (y - t);

    const dLdy = y - t; //            ∂L/∂ŷ
    const dydz = y * (1 - y); //      ∂ŷ/∂zₒ
    const dO = dLdy * dydz; //        δₒ = ∂L/∂zₒ
    const d1 = dO * p.v1 * h1 * (1 - h1); // δ₁ = ∂L/∂z₁
    const d2 = dO * p.v2 * h2 * (1 - h2); // δ₂ = ∂L/∂z₂
    const g = {
      v1: dO * h1,
      v2: dO * h2,
      w11: d1 * x[0],
      w21: d1 * x[1],
      w12: d2 * x[0],
      w22: d2 * x[1],
    };
    return { p: { ...p }, x: [...x], t, z1, z2, h1, h2, zo, y, L, dLdy, dydz, dO, d1, d2, g };
  }

  const sign = (v) => (v < 0 ? '−' : '');
  const fmt = (v) => sign(v) + Math.abs(v).toFixed(3);
  const fmtG = (v) => {
    const a = Math.abs(v);
    return sign(v) + (a >= 1 ? a.toFixed(3) : a.toPrecision(3));
  };

  function el(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function html(tag, cls, parent, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function mount(root) {
    const modeName = MODES[root.dataset.mode] ? root.dataset.mode : 'backward';
    const mode = MODES[modeName];
    const backwardLike = modeName === 'backward' || modeName === 'frozen';
    const st = {
      p: { ...INITIAL },
      x: [1.0, 0.5],
      t: 0.9,
      lr: 1.0,
      pos: 0,
      anim: null,
      comp: null,
      history: [],
      selected: mode.select ? 'w11' : null,
      hover: null, // weight under the mouse, in the backward figure
      running: false,
    };
    st.comp = run(st.p, st.x, st.t);
    if (mode.chart) st.history = [st.comp.L];

    // In the frozen figure, the output weights are never updated and their gradients are never computed.
    const isFrozen = (k) => !!mode.freeze && k[0] === 'v';

    // Weights after the update, in the backward figure. Follows the learning rate slider live.
    const updatedP = () => {
      const q = {};
      for (const k of KEYS) q[k] = isFrozen(k) ? st.comp.p[k] : st.comp.p[k] - st.lr * st.comp.g[k];
      return q;
    };

    // ---------- network SVG ----------
    const svg = el('svg', { viewBox: '0 55 760 295', class: 'bp-net', role: 'img', 'aria-label': 'A neural network with two inputs, two hidden units and one output' }, root);
    const gGrad = el('g', {}, svg);
    const gEdges = el('g', {}, svg);
    const gPulses = el('g', {}, svg);
    const gHit = el('g', {}, svg);
    const gNodes = el('g', {}, svg);
    const gPills = el('g', {}, svg);

    const lerp = (a, b, s) => [POS[a][0] + (POS[b][0] - POS[a][0]) * s, POS[a][1] + (POS[b][1] - POS[a][1]) * s];

    const edges = EDGES.map((e) => {
      const [x1, y1] = POS[e.a];
      const [x2, y2] = POS[e.b];
      const under = el('line', { x1, y1, x2, y2, stroke: COLOR.grad, 'stroke-linecap': 'round', opacity: 0 }, gGrad);
      const line = el('line', { x1, y1, x2, y2, 'stroke-linecap': 'round', class: 'bp-dim' }, gEdges);
      // Wide invisible line, so the edge itself can be hovered and clicked.
      const hit = mode.select ? el('line', { x1, y1, x2, y2, stroke: 'transparent', 'stroke-width': 16, class: 'bp-hit' }, gHit) : null;
      const pulse = el('circle', { r: 4.5, opacity: 0 }, gPulses);
      const [cx, cy] = lerp(e.a, e.b, e.f);
      const pill = el('g', { transform: `translate(${cx},${cy})`, class: 'bp-pill bp-dim', tabindex: 0 }, gPills);
      const rect = el('rect', { x: -46, y: -12, width: 92, height: 24, rx: 7 }, pill);
      const t1 = el('text', { x: 0, y: 4, 'text-anchor': 'middle', class: 'bp-pill-w' }, pill);
      const name = el('tspan', { fill: COLOR.muted }, t1);
      name.textContent = NAME[e.k] + ' ';
      const val = el('tspan', { 'font-weight': 600 }, t1);
      const t2 = el('text', { x: 0, y: 23, 'text-anchor': 'middle', class: 'bp-pill-g', fill: COLOR.grad }, pill);
      return { ...e, under, line, hit, pulse, pill, rect, val, t2 };
    });

    el('line', { x1: POS.y[0], y1: POS.y[1], x2: POS.L[0], y2: POS.L[1], stroke: '#bbb', 'stroke-dasharray': '4 4' }, gEdges);
    const yLPulse = el('circle', { r: 4.5, opacity: 0 }, gPulses);

    const nodes = {};
    for (const id of ['x1', 'x2', 'h1', 'h2', 'y']) {
      const [cx, cy] = POS[id];
      const g = el('g', { class: 'bp-dim' }, gNodes);
      const circle = el('circle', { cx, cy, r: 28, stroke: COLOR.ink, 'stroke-width': 1.5, fill: '#fff' }, g);
      const label = el('text', { x: cx, y: cy - 38, 'text-anchor': 'middle', class: 'bp-node-name' }, g);
      label.textContent = { x1: 'x₁', x2: 'x₂', h1: 'h₁', h2: 'h₂', y: 'ŷ' }[id];
      const value = el('text', { x: cx, y: cy + 5, 'text-anchor': 'middle', class: 'bp-node-val' }, g);
      const zText = el('text', { x: cx, y: cy + 46, 'text-anchor': 'middle', class: 'bp-small', fill: COLOR.muted }, g);
      const dText = el('text', { x: cx, y: cy + 63, 'text-anchor': 'middle', class: 'bp-small', fill: COLOR.grad }, g);
      nodes[id] = { g, circle, value, zText, dText };
    }
    [['input', 80], ['hidden', 320], ['output', 560]].forEach(([s, x]) => {
      const t = el('text', { x, y: 342, 'text-anchor': 'middle', class: 'bp-caption' }, gNodes);
      t.textContent = s;
    });

    const lossG = el('g', {}, gNodes);
    el('rect', { x: 645, y: 155, width: 90, height: 50, rx: 8, fill: '#fff', stroke: COLOR.ink, 'stroke-width': 1.5 }, lossG);
    const lossName = el('text', { x: 690, y: 142, 'text-anchor': 'middle', class: 'bp-node-name' }, lossG);
    lossName.textContent = 'loss L';
    const lossVal = el('text', { x: 690, y: 185, 'text-anchor': 'middle', class: 'bp-node-val' }, lossG);
    const targetText = el('text', { x: 690, y: 226, 'text-anchor': 'middle', class: 'bp-small', fill: COLOR.muted }, lossG);
    const dLText = el('text', { x: 690, y: 243, 'text-anchor': 'middle', class: 'bp-small', fill: COLOR.grad }, lossG);

    // ---------- step caption ----------
    const status = mode.max ? html('div', 'bp-status', root) : null;

    // ---------- controls ----------
    const controls = html('div', 'bp-controls', root);
    const mainBtn = html('button', 'bp-btn bp-primary', controls);
    let prevBtn = null;
    let nextBtn = null;
    let oneStepBtn = null;
    if (mode.max) {
      prevBtn = html('button', 'bp-btn', controls, '◂ Step');
      nextBtn = html('button', 'bp-btn', controls, 'Step ▸');
      prevBtn.title = 'Go back one layer';
      nextBtn.title = 'Go forward one layer';
    } else {
      oneStepBtn = html('button', 'bp-btn', controls, 'One step');
    }
    const resetBtn = html('button', 'bp-btn', controls, 'Reset');
    const sliders = html('div', 'bp-sliders', root);

    function slider(label, min, max, step, get, set) {
      const wrap = html('label', 'bp-slider', sliders);
      html('span', 'bp-slider-name', wrap, label);
      const input = html('input', '', wrap);
      Object.assign(input, { type: 'range', min, max, step });
      const out = html('span', 'bp-slider-val', wrap);
      const show = () => {
        input.value = get();
        out.textContent = Number(get()).toFixed(2);
      };
      show();
      input.addEventListener('input', () => {
        set(parseFloat(input.value));
        show();
      });
      return show;
    }
    const SLIDERS = {
      x1: () => slider('input x₁', -1, 1, 0.05, () => st.x[0], (v) => { st.x[0] = v; changed(); }),
      x2: () => slider('input x₂', -1, 1, 0.05, () => st.x[1], (v) => { st.x[1] = v; changed(); }),
      t: () => slider('target t', 0.05, 0.95, 0.05, () => st.t, (v) => { st.t = v; changed(); }),
      lr: () => slider('learning rate η', 0.1, 5, 0.1, () => st.lr, (v) => { st.lr = v; render(); }),
    };
    const sliderViews = mode.sliders.map((s) => SLIDERS[s]());

    // ---------- gradient panel (backward) ----------
    let panel = null;
    if (mode.panel) {
      const box = html('div', 'bp-panel', root);
      panel = {
        title: html('div', 'bp-panel-title', box),
        chips: html('div', 'bp-chips', box),
        update: html('div', 'bp-update', box),
      };
    }

    // ---------- loss chart (train) ----------
    let chart = null;
    if (mode.chart) {
      const svgC = el('svg', { viewBox: '0 0 760 150', class: 'bp-chart' }, root);
      el('path', { d: 'M50 25 V125 H740', fill: 'none', stroke: '#ccc' }, svgC);
      chart = {
        line: el('polyline', { fill: 'none', stroke: COLOR.ink, 'stroke-width': 2, 'stroke-linejoin': 'round' }, svgC),
        dot: el('circle', { r: 4, fill: COLOR.ink }, svgC),
        top: el('text', { x: 44, y: 30, 'text-anchor': 'end', class: 'bp-small', fill: COLOR.muted }, svgC),
        label: el('text', { x: 740, y: 143, 'text-anchor': 'end', class: 'bp-small', fill: COLOR.muted }, svgC),
        title: el('text', { x: 50, y: 12, class: 'bp-small', fill: COLOR.muted }, svgC),
      };
      el('text', { x: 44, y: 129, 'text-anchor': 'end', class: 'bp-small', fill: COLOR.muted }, svgC).textContent = '0';
    }

    // ---------- timeline ----------
    function animateTo(to, ms) {
      const from = st.pos;
      if (to === from) return;
      const a = { from, to, t0: performance.now(), dur: Math.abs(to - from) * ms };
      st.anim = a;
      const tick = (now) => {
        if (st.anim !== a) return;
        const u = clamp((now - a.t0) / a.dur, 0, 1);
        st.pos = from + (to - from) * u;
        if (u >= 1) {
          st.pos = to;
          st.anim = null;
        }
        render();
        if (st.anim === a) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
      render();
    }

    function main() {
      if (st.anim) return;
      if (modeName === 'train') {
        st.running = !st.running;
        if (st.running) {
          st.stopAt = st.history.length - 1 + TRAIN_STEPS;
          trainLoop();
        }
        render();
      } else if (modeName === 'forward') {
        if (st.pos >= mode.max) st.pos = 0;
        animateTo(mode.max, RUN_MS);
      } else if (st.pos < 3) {
        animateTo(3, RUN_MS);
      } else if (st.pos < 4) {
        animateTo(4, RUN_MS);
      } else {
        reset();
      }
    }
    function stepBy(dir) {
      if (st.anim) return;
      const to = clamp(dir > 0 ? Math.floor(st.pos) + 1 : Math.ceil(st.pos) - 1, 0, mode.max);
      animateTo(to, STEP_MS);
    }

    // One gradient descent step, used by the training figure.
    function trainStep() {
      for (const k of KEYS) st.p[k] -= st.lr * st.comp.g[k];
      st.comp = run(st.p, st.x, st.t);
      st.history.push(st.comp.L);
    }
    function trainLoop() {
      let last = 0;
      const tick = (now) => {
        if (!st.running) return;
        if (now - last >= 70) {
          last = now;
          trainStep();
          if (st.history.length - 1 >= st.stopAt) st.running = false;
          render();
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }

    // Weights, inputs or target changed by hand.
    function changed() {
      if (st.anim) st.pos = Math.floor(st.pos);
      st.anim = null;
      st.running = false;
      st.comp = run(st.p, st.x, st.t);
      // The forward figure keeps its step, so values stay live while dragging.
      // The backward figure goes back to the start: the gradients are no longer valid.
      if (backwardLike) st.pos = 0;
      render();
    }
    function reset() {
      st.anim = null;
      st.running = false;
      st.p = { ...INITIAL };
      st.comp = run(st.p, st.x, st.t);
      st.pos = 0;
      st.history = mode.chart ? [st.comp.L] : [];
      sliderViews.forEach((show) => show());
      render();
    }

    mainBtn.addEventListener('click', main);
    resetBtn.addEventListener('click', reset);
    if (prevBtn) prevBtn.addEventListener('click', () => stepBy(-1));
    if (nextBtn) nextBtn.addEventListener('click', () => stepBy(1));
    if (oneStepBtn) {
      oneStepBtn.addEventListener('click', () => {
        st.running = false;
        trainStep();
        render();
      });
    }

    // Weights: drag horizontally to change, click to inspect.
    edges.forEach((e) => {
      let start = null;
      e.pill.addEventListener('pointerdown', (ev) => {
        start = { x: ev.clientX, w: st.p[e.k], moved: false };
        e.pill.setPointerCapture(ev.pointerId);
        ev.preventDefault();
      });
      e.pill.addEventListener('pointermove', (ev) => {
        if (!start) return;
        const dx = ev.clientX - start.x;
        if (Math.abs(dx) > 3) start.moved = true;
        if (!start.moved) return;
        st.p[e.k] = Math.round(clamp(start.w + dx * 0.01, -3, 3) * 100) / 100;
        if (mode.select) st.selected = e.k;
        changed();
      });
      const end = () => {
        if (start && !start.moved && mode.select) {
          st.selected = e.k;
          render();
        }
        start = null;
      };
      e.pill.addEventListener('pointerup', end);
      e.pill.addEventListener('pointercancel', () => (start = null));
      // Hover a weight (its label or its edge) to highlight the path its gradient flows through.
      if (mode.select) {
        const setHover = (k) => {
          if (st.hover === k) return;
          st.hover = k;
          render();
        };
        for (const target of [e.pill, e.hit]) {
          target.addEventListener('pointerenter', () => setHover(e.k));
          target.addEventListener('pointerleave', () => setHover(null));
        }
        e.pill.addEventListener('focus', () => setHover(e.k));
        e.pill.addEventListener('blur', () => setHover(null));
        e.hit.addEventListener('click', () => {
          st.selected = e.k;
          render();
        });
      }
      e.pill.addEventListener('keydown', (ev) => {
        if (mode.select && (ev.key === 'Enter' || ev.key === ' ')) {
          st.selected = e.k;
          render();
          ev.preventDefault();
        }
      });
    });

    // ---------- rendering ----------
    // f: forward progress 0..3, b: backward progress 0..3, up: update progress 0..1
    function progress() {
      if (modeName === 'forward') return { f: st.pos, b: 0, up: 0 };
      if (backwardLike) return { f: 3, b: Math.min(st.pos, 3), up: ease(clamp(st.pos - 3, 0, 1)) };
      return { f: 3, b: 0, up: 0 };
    }

    function placePulse(circle, a, b, s, color) {
      if (s === null) {
        circle.setAttribute('opacity', 0);
        return;
      }
      const [x, y] = lerp(a, b, ease(s));
      circle.setAttribute('cx', x);
      circle.setAttribute('cy', y);
      circle.setAttribute('fill', color);
      circle.setAttribute('opacity', 1);
    }
    // The chain from the loss back to a weight: L ← ŷ ← (vⱼ ← hⱼ) ← weight ← input.
    function pathFor(k) {
      if (!k) return null;
      if (k[0] === 'v') return { edges: new Set([k]), nodes: new Set(['y', 'h' + k[1]]) };
      const i = k[1];
      const j = k[2];
      return { edges: new Set([k, 'v' + j]), nodes: new Set(['y', 'h' + j, 'x' + i]) };
    }

    // Position inside the step [lo, lo + 1] of the timeline, or null outside it.
    const seg = (v, lo) => (v > lo && v < lo + 1 ? v - lo : null);

    function render() {
      const { f, b, up } = progress();
      const c = st.comp;
      const updating = up > 0;
      const after = updating ? updatedP() : null;
      const path = pathFor(st.hover);
      const weight = (k) => (updating ? c.p[k] + (after[k] - c.p[k]) * up : st.p[k]);

      edges.forEach((e) => {
        const w = weight(e.k);
        e.line.setAttribute('stroke', w >= 0 ? COLOR.pos : COLOR.neg);
        e.line.setAttribute('stroke-width', 1.2 + 3 * Math.min(Math.abs(w), 2));
        const onPath = !path || path.edges.has(e.k);
        e.line.setAttribute('opacity', onPath ? 0.8 : 0.12);
        e.pill.setAttribute('opacity', onPath ? 1 : 0.3);
        e.val.textContent = fmt(w);
        e.val.setAttribute('fill', w >= 0 ? COLOR.pos : COLOR.neg);

        const frozen = isFrozen(e.k);
        const showG = !frozen && b >= (e.layer === 2 ? 2 : 3);
        const g = c.g[e.k];
        e.under.setAttribute('opacity', showG ? (onPath ? 0.35 : 0.08) * (1 - up) : 0);
        e.under.setAttribute('stroke-width', 3 + Math.min(Math.abs(g) * 150, 14));
        e.t2.textContent = frozen ? '❄ frozen' : showG ? '∂ ' + fmtG(g) : '';
        e.t2.setAttribute('fill', frozen ? COLOR.frozen : COLOR.grad);
        e.rect.setAttribute('height', showG || frozen ? 40 : 24);
        const sel = st.selected === e.k;
        const moving = updating && !frozen;
        e.rect.setAttribute('stroke', moving ? COLOR.ok : sel ? COLOR.ink : frozen ? '#b9c8d8' : '#ccc');
        e.rect.setAttribute('stroke-width', sel || moving ? 2 : 1);
        e.rect.setAttribute('fill', frozen ? '#eef3f8' : '#fff');

        let s = null;
        let color = '#555';
        if (modeName === 'forward') s = seg(f, e.layer - 1);
        if (backwardLike) {
          const sb = seg(b, e.layer === 2 ? 1 : 2);
          if (sb !== null) {
            s = 1 - sb;
            color = COLOR.grad;
          }
        }
        placePulse(e.pulse, e.a, e.b, s, color);
      });
      if (modeName === 'forward') placePulse(yLPulse, 'y', 'L', seg(f, 2), '#555');
      else if (backwardLike && seg(b, 0) !== null) placePulse(yLPulse, 'y', 'L', 1 - seg(b, 0), COLOR.grad);
      else placePulse(yLPulse, 'y', 'L', null);

      // Opaque blend of white and blue, so edges don't show through the nodes.
      const fill = (a) => {
        const m = 0.06 + 0.4 * clamp(a, 0, 1);
        const mix = (v) => Math.round(255 + (v - 255) * m);
        return `rgb(${mix(47)},${mix(123)},${mix(191)})`;
      };
      for (const i of [1, 2]) {
        const n = nodes['x' + i];
        n.value.textContent = fmt(st.x[i - 1]);
        n.circle.setAttribute('fill', fill(Math.abs(st.x[i - 1])));
      }
      for (const j of [1, 2]) {
        const n = nodes['h' + j];
        const on = f >= 1;
        n.value.textContent = on ? fmt(c['h' + j]) : '';
        n.circle.setAttribute('fill', on ? fill(c['h' + j]) : '#fff');
        n.zText.textContent = on ? `z${SUB[j]} = ${fmt(c['z' + j])}` : '';
        n.dText.textContent = b >= 2 ? `δ${SUB[j]} = ${fmtG(c['d' + j])}` : '';
      }
      for (const id in nodes) nodes[id].g.setAttribute('opacity', !path || path.nodes.has(id) ? 1 : 0.3);
      const ny = nodes.y;
      ny.value.textContent = f >= 2 ? fmt(c.y) : '';
      ny.circle.setAttribute('fill', f >= 2 ? fill(c.y) : '#fff');
      ny.zText.textContent = f >= 2 ? `zₒ = ${fmt(c.zo)}` : '';
      ny.dText.textContent = b >= 1 ? `δₒ = ${fmtG(c.dO)}` : '';
      lossVal.textContent = f >= 3 ? fmtG(c.L) : '';
      targetText.textContent = `target t = ${st.t.toFixed(2)}`;
      dLText.textContent = b > 0.05 ? `∂L/∂ŷ = ${fmtG(c.dLdy)}` : '';

      renderButtons();
      if (status) renderStatus();
      if (panel) renderPanel(b, up);
      if (chart) renderChart();
    }

    function renderButtons() {
      const busy = !!st.anim;
      let label;
      if (modeName === 'train') label = st.running ? 'Pause' : st.history.length > 1 ? `Train ${TRAIN_STEPS} more steps ▶▶` : `Train ${TRAIN_STEPS} steps ▶▶`;
      else if (modeName === 'forward') label = st.pos >= 3 ? 'Replay forward pass ▶' : st.pos > 0 ? 'Finish forward pass ▶' : 'Forward pass ▶';
      else if (st.pos < 3) label = st.pos > 0 ? 'Finish backward pass ◀' : '◀ Backward pass';
      else label = st.pos < 4 ? 'Update weights' : 'Start over';
      mainBtn.textContent = label;
      mainBtn.disabled = busy;
      if (prevBtn) prevBtn.disabled = busy || st.pos <= 0;
      if (nextBtn) nextBtn.disabled = busy || st.pos >= mode.max;
    }

    // Describes the step being shown, or the one being animated towards.
    function renderStatus() {
      const c = st.comp;
      const k = st.anim ? st.anim.to : Math.round(st.pos);
      let text;
      if (modeName === 'forward') {
        text = [
          `The inputs x₁ = ${fmt(c.x[0])} and x₂ = ${fmt(c.x[1])} are ready. Nothing else is computed yet.`,
          `Hidden layer: z₁ = w₁₁x₁ + w₂₁x₂ = ${fmt(c.z1)}, so h₁ = σ(z₁) = ${fmt(c.h1)}. Same for h₂ = σ(${fmt(c.z2)}) = ${fmt(c.h2)}.`,
          `Output: zₒ = v₁h₁ + v₂h₂ = ${fmt(c.zo)}, so ŷ = σ(zₒ) = ${fmt(c.y)}.`,
          `Loss: L = ½(ŷ − t)² = ½(${fmt(c.y)} − ${fmt(c.t)})² = ${fmtG(c.L)}.`,
        ][k];
      } else if (mode.freeze) {
        const newL = run(updatedP(), c.x, c.t).L;
        text = [
          `The forward pass is done: ŷ = ${fmt(c.y)} and L = ${fmtG(c.L)}. The output layer is frozen: only the first layer will be trained.`,
          `Output: ∂L/∂ŷ = ŷ − t = ${fmtG(c.dLdy)}. Through the sigmoid, δₒ = ∂L/∂ŷ · ŷ(1 − ŷ) = ${fmtG(c.dO)}. Same as before.`,
          `v₁ and v₂ are frozen, so ∂L/∂v₁ and ∂L/∂v₂ are skipped. But the error still has to go through them to reach the first layer: δ₁ = δₒ · v₁ · h₁(1 − h₁) = ${fmtG(c.d1)}, and δ₂ = ${fmtG(c.d2)} the same way.`,
          `First layer weights: exactly as before, each gradient is the δ of the unit the weight feeds into, times its input. For example ∂L/∂w₁₁ = δ₁ · x₁ = ${fmtG(c.g.w11)}.`,
          `Update: only the first layer moves, with η = ${st.lr.toFixed(1)}. v₁ and v₂ keep their values. The loss goes from ${fmtG(c.L)} to ${fmtG(newL)}.`,
        ][k];
      } else {
        const newL = run(updatedP(), c.x, c.t).L;
        text = [
          `The forward pass is done: ŷ = ${fmt(c.y)} and L = ${fmtG(c.L)}. Now the error goes backwards, one layer at a time.`,
          `Output: ∂L/∂ŷ = ŷ − t = ${fmtG(c.dLdy)}. Through the sigmoid, δₒ = ∂L/∂ŷ · ŷ(1 − ŷ) = ${fmtG(c.dO)}.`,
          `Output weights: ∂L/∂v₁ = δₒ · h₁ and ∂L/∂v₂ = δₒ · h₂. The error reaches the hidden units: δ₁ = δₒ · v₁ · h₁(1 − h₁) = ${fmtG(c.d1)}, and δ₂ = ${fmtG(c.d2)} the same way.`,
          `First layer weights: each gradient is the δ of the unit the weight feeds into, times its input. For example ∂L/∂w₁₁ = δ₁ · x₁ = ${fmtG(c.g.w11)}. Every gradient is now known.`,
          `Update: every weight moves by −η · ∂L/∂w, with η = ${st.lr.toFixed(1)}. The loss goes from ${fmtG(c.L)} to ${fmtG(newL)}.`,
        ][k];
      }
      status.innerHTML = '';
      html('strong', '', status, `Step ${k} of ${mode.max}  `);
      html('span', '', status, text);
    }

    function renderPanel(b, up) {
      const k = st.hover || st.selected;
      const c = st.comp;
      const isV = k[0] === 'v';
      const j = Number(k[isV ? 1 : 2]);
      const i = isV ? 0 : Number(k[1]);
      const shown = b >= (isV ? 2 : 3);
      const factors = [
        { sym: '(ŷ − t)', val: c.dLdy, cap: '∂L/∂ŷ' },
        { sym: 'ŷ(1 − ŷ)', val: c.dydz, cap: '∂ŷ/∂zₒ' },
      ];
      if (isV) {
        factors.push({ sym: `h${SUB[j]}`, val: c['h' + j], cap: `∂zₒ/∂v${SUB[j]}` });
      } else {
        const h = c['h' + j];
        factors.push(
          { sym: `v${SUB[j]}`, val: c.p['v' + j], cap: `∂zₒ/∂h${SUB[j]}` },
          { sym: `h${SUB[j]}(1 − h${SUB[j]})`, val: h * (1 - h), cap: `∂h${SUB[j]}/∂z${SUB[j]}` },
          { sym: `x${SUB[i]}`, val: c.x[i - 1], cap: `∂z${SUB[j]}/∂w${SUB[i]}${SUB[j]}` }
        );
      }

      panel.title.innerHTML = '';
      html('strong', '', panel.title, `Gradient of ${NAME[k]}`);
      html('span', 'bp-hint', panel.title, '  ·  hover a weight to see the path of its gradient, click to keep it');

      panel.chips.innerHTML = '';
      if (isFrozen(k)) {
        panel.update.classList.remove('bp-update-active');
        panel.update.textContent = `${NAME[k]} is frozen: ∂L/∂${NAME[k]} is never computed and ${NAME[k]} is not updated. Its value is still used to send the error back to h${SUB[j]}.`;
        return;
      }
      const lhs = html('div', 'bp-chip bp-chip-lhs', panel.chips);
      html('div', 'bp-chip-sym', lhs, `∂L/∂${NAME[k]}`);
      html('div', 'bp-chip-val', lhs, shown ? fmtG(c.g[k]) : '?');
      html('div', 'bp-op', panel.chips, '=');
      factors.forEach((fa, n) => {
        if (n) html('div', 'bp-op', panel.chips, '×');
        const chip = html('div', 'bp-chip', panel.chips);
        html('div', 'bp-chip-sym', chip, fa.sym);
        html('div', 'bp-chip-val', chip, shown ? fmtG(fa.val) : '?');
        html('div', 'bp-chip-cap', chip, fa.cap);
      });

      panel.update.classList.toggle('bp-update-active', up > 0);
      if (!shown) {
        panel.update.textContent = b === 0 ? 'Run the backward pass to compute this gradient.' : 'The backward pass has not reached this weight yet.';
        return;
      }
      const old = c.p[k];
      const g = c.g[k];
      panel.update.textContent = `${NAME[k]} ← ${NAME[k]} − η · ∂L/∂${NAME[k]} = ${fmt(old)} − ${st.lr.toFixed(1)} × (${fmtG(g)}) = ${fmt(old - st.lr * g)}`;
    }

    function renderChart() {
      const h = st.history;
      const steps = h.length - 1;
      chart.title.textContent = `loss after ${steps} step${steps === 1 ? '' : 's'}`;
      const max = Math.max(...h) * 1.1 || 1;
      const n = Math.max(h.length, 50);
      const px = (i) => 50 + (690 * i) / (n - 1);
      const py = (v) => 125 - (95 * v) / max;
      chart.line.setAttribute('points', h.map((v, i) => `${px(i)},${py(v)}`).join(' '));
      chart.dot.setAttribute('cx', px(h.length - 1));
      chart.dot.setAttribute('cy', py(h[h.length - 1]));
      chart.top.textContent = fmtG(max);
      chart.label.textContent = `L = ${fmtG(h[h.length - 1])}, ŷ = ${fmt(st.comp.y)}`;
    }

    render();
  }

  function init() {
    document.querySelectorAll('.bp-figure').forEach(mount);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
