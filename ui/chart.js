(() => {
  const spec = JSON.parse(document.getElementById('chart-data').textContent);
  const shell = document.querySelector('.chart-shell');
  const expand = document.querySelector('.chart-expand');
  const status = document.querySelector('.chart-status');
  const reset = document.querySelector('[data-zoom="reset"]');
  const stage = document.querySelector('.chart-stage');
  const legend = document.querySelector('.chart-controls');
  const reader = document.querySelector('.chart-reader');
  const [axes, lines, cursor] = stage.querySelectorAll('canvas');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const visible = spec.series.map(() => true);
  const indexLast = spec.x.length - 1;
  const categorical = spec.kind === 'bar';
  const number = new Intl.NumberFormat('en', {maximumFractionDigits: 3});
  const axisNumber = new Intl.NumberFormat('en', {maximumFractionDigits: 2, notation: 'compact'});
  let width, height, box, snapped = -1, initial = true;
  const full = {xMin: spec.xMin, xMax: spec.xMax, yMin: spec.yMin, yMax: spec.yMax};
  const view = {...full};
  const maxXZoom = categorical ? spec.x.length : 48;
  let latched = false, redraw = 0, drag = null, pinch = null, gestureScale = 1;
  const pointers = new Map();

  const clamp = (value, lo, hi) => Math.max(lo, Math.min(hi, value));
  const zoomed = () => view.xMax - view.xMin < (full.xMax - full.xMin) * .99999 ||
                       view.yMax - view.yMin < (full.yMax - full.yMin) * .99999;
  const position = event => {
    const bounds = stage.getBoundingClientRect();
    return {x: event.clientX - bounds.left, y: event.clientY - bounds.top};
  };
  const plotContains = p => p.x >= box.left && p.x <= box.right && p.y >= box.top && p.y <= box.bottom;

  function setAxis(axis, span, lower) {
    const min = axis + 'Min', max = axis + 'Max';
    view[min] = clamp(lower, full[min], full[max] - span);
    view[max] = view[min] + span;
  }

  function changeView() {
    reset.disabled = !zoomed();
    stage.dataset.zoomed = String(zoomed());
    const scale = (full.yMax - full.yMin) / (view.yMax - view.yMin);
    stage.dataset.zoomScale = scale.toFixed(3);
    if (!redraw) redraw = requestAnimationFrame(() => {
      redraw = 0;
      if (!box) return;
      drawAxes();
      drawSeries();
      inspect(snapped >= 0 && inView(snapped) ? snapped : -1);
    });
  }

  function zoom(factor, p = {x: box.left + box.width / 2, y: box.top + box.height / 2}) {
    const xFraction = clamp((p.x - box.left) / box.width, 0, 1);
    const yFraction = clamp((box.bottom - p.y) / box.height, 0, 1);
    for (const [axis, fraction, limit] of [['x', xFraction, maxXZoom], ['y', yFraction, 32]]) {
      const total = full[axis + 'Max'] - full[axis + 'Min'];
      const old = view[axis + 'Max'] - view[axis + 'Min'];
      const span = clamp(old / factor, total / limit, total);
      setAxis(axis, span, view[axis + 'Min'] + fraction * (old - span));
    }
    changeView();
  }

  function pan(dx, dy) {
    const spanX = view.xMax - view.xMin;
    const spanY = view.yMax - view.yMin;
    setAxis('x', spanX, view.xMin - dx * spanX / box.width);
    setAxis('y', spanY, view.yMin + dy * spanY / box.height);
    changeView();
  }

  function resetView() {
    Object.assign(view, full);
    changeView();
    status.textContent = 'Showing the full chart.';
  }

  function dataX(i) { return categorical ? i + .5 : spec.x[i]; }
  function inView(i) { return dataX(i) >= view.xMin && dataX(i) <= view.xMax; }
  const categoryWidth = () => box.width / (view.xMax - view.xMin);

  function formatX(x, seconds = false) {
    if (categorical) return String(x);
    if (spec.clock) {
      const totalSeconds = Math.round(x * 3600);
      const mins = seconds ? Math.floor(totalSeconds / 60) : Math.round(x * 60);
      return String(Math.floor(mins / 60)).padStart(2, '0') + ':' + String(mins % 60).padStart(2, '0') + (seconds ? ':' + String(totalSeconds % 60).padStart(2, '0') : '');
    }
    return axisNumber.format(x);
  }

  function xAt(value) {
    return box.left + (value - view.xMin) / (view.xMax - view.xMin) * box.width;
  }

  function yAt(value) {
    return box.bottom - (value - view.yMin) / (view.yMax - view.yMin) * box.height;
  }

  function nearest(pixel) {
    const target = view.xMin + (pixel - box.left) / box.width * (view.xMax - view.xMin);
    if (categorical) return clamp(Math.floor(target), 0, indexLast);
    let lo = 0;
    let hi = indexLast;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (spec.x[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo > 0 && target - spec.x[lo - 1] < spec.x[lo] - target ? lo - 1 : lo;
  }

  function drawAxes() {
    const ctx = axes.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px system-ui';
    ctx.fillStyle = '#435975';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; i++) {
      const value = view.yMin + i * (view.yMax - view.yMin) / 4;
      const y = yAt(value);
      ctx.beginPath();
      ctx.strokeStyle = '#e1e9f5';
      ctx.moveTo(box.left, y);
      ctx.lineTo(box.right, y);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(axisNumber.format(value), box.left - 7, y);
    }
    if (spec.units) {
      ctx.textAlign = 'left';
      ctx.fillText(spec.units, 3, 7);
    }
    ctx.textAlign = 'center';
    if (categorical) {
      const skip = Math.max(1, Math.ceil(66 / categoryWidth()));
      for (let i = Math.max(0, Math.ceil(view.xMin - .5)); i <= indexLast && inView(i); i += skip) {
        ctx.fillText(spec.x[i], xAt(dataX(i)), box.bottom + 15, Math.max(46, categoryWidth() * skip - 6));
      }
      return;
    }
    const ticks = width < 390 ? 3 : 6;
    for (let i = 0; i <= ticks; i++) {
      const value = view.xMin + i * (view.xMax - view.xMin) / ticks;
      const label = spec.clock && view.xMax - view.xMin < .18 ? formatX(value, true) : formatX(value);
      ctx.fillText(label, xAt(value), box.bottom + 15, 66);
    }
  }

  function drawSeries() {
    const ctx = lines.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 2.2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.left - 3, box.top - 3, box.width + 6, box.height + 6);
    ctx.clip();
    spec.series.forEach((series, index) => {
      if (!visible[index]) return;
      ctx.fillStyle = ctx.strokeStyle = series.color;
      if (categorical) {
        const slot = Math.min(280, categoryWidth() * .76);
        const bar = slot / spec.series.length;
        series.y.forEach((value, i) => {
          if (value === null) return;
          const y = yAt(value);
          const baseline = yAt(0);
          ctx.beginPath();
          ctx.roundRect(xAt(dataX(i)) - slot / 2 + bar * index, Math.min(y, baseline),
                        Math.max(bar - 2, 1), Math.max(Math.abs(baseline - y), 1), 3);
          ctx.fill();
        });
        return;
      }
      if (series.band) {
        const lower = spec.series.find(s => s.name === 'Minimum');
        const upper = spec.series.find(s => s.name === 'Maximum');
        if (lower && upper && visible[spec.series.indexOf(lower)] && visible[spec.series.indexOf(upper)]) {
          ctx.beginPath();
          for (let i = 0; i <= indexLast; i++) ctx.lineTo(xAt(spec.x[i]), yAt(lower.y[i]));
          for (let i = indexLast; i >= 0; i--) ctx.lineTo(xAt(spec.x[i]), yAt(upper.y[i]));
          ctx.closePath();
          ctx.fillStyle = '#2468e00c';
          ctx.fill();
        }
      }
      ctx.setLineDash(series.dash ? [4, 4] : []);
      ctx.beginPath();
      let previous = null;
      let count = 0;
      series.y.forEach((value, i) => {
        if (value === null) return;
        const x = xAt(spec.x[i]);
        const y = yAt(value);
        if (previous === null) ctx.moveTo(x, y);
        else {
          if (spec.stepped) ctx.lineTo(x, previous);
          ctx.lineTo(x, y);
        }
        count++;
        previous = y;
      });
      ctx.stroke();
      if (count === 1) {
        const i = series.y.findIndex(v => v !== null);
        ctx.beginPath();
        ctx.arc(xAt(spec.x[i]), yAt(series.y[i]), 3, 0, 2 * Math.PI);
        ctx.fillStyle = series.color;
        ctx.fill();
      }
    });
    ctx.restore();
  }

  function inspect(index) {
    const ctx = cursor.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    snapped = index;
    reader.dataset.visible = String(index >= 0);
    if (index < 0) return;
    const title = formatX(spec.x[index]);
    const x = xAt(dataX(index));
    if (categorical) {
      const slot = Math.min(280, categoryWidth() * .76);
      ctx.fillStyle = '#2468e015';
      ctx.fillRect(x - slot / 2 - 4, box.top, slot + 8, box.height);
    }
    ctx.strokeStyle = '#4473ad';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, box.top);
    ctx.lineTo(x, box.bottom);
    ctx.stroke();

    const heading = document.createElement('strong');
    heading.textContent = title;
    reader.replaceChildren(heading);
    const spoken = [];
    spec.series.forEach((series, i) => {
      if (!visible[i]) return;
      const value = series.y[index];
      const row = document.createElement('div');
      const label = document.createElement('span');
      const amount = document.createElement('b');
      label.textContent = series.name;
      amount.textContent = value === null ? 'No sample' : number.format(value) + (spec.units ? ' ' + spec.units : '');
      row.append(label, amount);
      reader.append(row);
      spoken.push(series.name + ' ' + amount.textContent);
      if (!categorical && value !== null && value >= view.yMin && value <= view.yMax) {
        ctx.beginPath();
        ctx.arc(x, yAt(value), 4.4, 0, 2 * Math.PI);
        ctx.fillStyle = '#fff';
        ctx.fill();
        ctx.strokeStyle = series.color;
        ctx.lineWidth = 2.3;
        ctx.stroke();
      }
    });
    const offset = x + reader.offsetWidth + 18 < width ? x + 12 : x - reader.offsetWidth - 12;
    reader.style.transform = 'translateX(' + Math.max(6, offset) + 'px)';
    stage.setAttribute('aria-valuenow', index);
    stage.setAttribute('aria-valuetext', title + '. ' + spoken.join('. '));
  }

  function resize() {
    width = stage.clientWidth;
    height = stage.clientHeight;
    if (width < 90 || height < 40) return;
    const ratio = Math.min(devicePixelRatio, 2);
    const left = width < 400 ? 37 : 52;
    const right = width - (width < 400 ? 15 : 24);
    box = {left, right, top: 22, bottom: height - 24, width: right - left, height: height - 46};
    for (const canvas of [axes, lines, cursor]) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      canvas.getContext('2d').setTransform(ratio, 0, 0, ratio, 0, 0);
    }
    drawAxes();
    drawSeries();
    if (snapped >= 0 && inView(snapped)) inspect(snapped);
  }

  function reveal() {
    if (!initial || reducedMotion.matches) return;
    initial = false;
    lines.animate([{clipPath: 'inset(0 100% 0 0)'}, {clipPath: 'inset(0 0 0 0)'}],
                  {duration: 380, easing: 'cubic-bezier(.23,1,.32,1)'});
  }

  spec.series.forEach((series, index) => {
    const button = document.createElement('button');
    const chip = document.createElement('i');
    chip.setAttribute('aria-hidden', 'true');
    chip.style.setProperty('--series-color', series.color);
    button.type = 'button';
    button.setAttribute('aria-pressed', 'true');
    button.append(chip, series.name);
    button.addEventListener('click', () => {
      if (visible[index] && visible.filter(Boolean).length === 1) return;
      visible[index] = !visible[index];
      button.setAttribute('aria-pressed', String(visible[index]));
      drawSeries();
      inspect(snapped);
      if (!reducedMotion.matches) lines.animate([{opacity: .68}, {opacity: 1}], {duration: 150, easing: 'ease-out'});
    });
    legend.append(button);
  });

  function move(point) {
    if (!box) return;
    const index = nearest(point.x);
    if (!inView(index)) {
      inspect(-1);
      return;
    }
    if (index !== snapped) inspect(index);
  }

  function touchPair() {
    const [a, b] = pointers.values();
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y)};
  }

  stage.addEventListener('pointerdown', event => {
    if (!box || event.button !== 0) return;
    const p = position(event);
    latched = event.pointerType !== 'mouse';
    if (latched) pointers.set(event.pointerId, p);
    if (pointers.size === 2) {
      pinch = touchPair();
      drag = null;
      inspect(-1);
    } else {
      drag = plotContains(p) ? {id: event.pointerId, origin: p, last: p, moved: false} : null;
      move(p);
    }
    if (latched || (drag && zoomed())) stage.setPointerCapture(event.pointerId);
  });
  stage.addEventListener('pointermove', event => {
    const p = position(event);
    if (pointers.has(event.pointerId)) pointers.set(event.pointerId, p);
    if (pinch && pointers.size >= 2) {
      const next = touchPair();
      if (pinch.distance > 0 && next.distance > 0) zoom(next.distance / pinch.distance, pinch);
      pan(next.x - pinch.x, next.y - pinch.y);
      pinch = next;
    } else if (drag && drag.id === event.pointerId && zoomed() &&
              (drag.moved || Math.hypot(p.x - drag.origin.x, p.y - drag.origin.y) >= 4)) {
      if (!drag.moved) inspect(-1);
      drag.moved = true;
      pan(p.x - drag.last.x, p.y - drag.last.y);
      drag.last = p;
    } else {
      move(p);
    }
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    stage.addEventListener(type, event => {
      pointers.delete(event.pointerId);
      if (pointers.size < 2) pinch = null;
      if (drag?.id === event.pointerId) drag = null;
    });
  }
  stage.addEventListener('wheel', event => {
    if (!box) return;
    const p = position(event);
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? box.height : 1;
    if ((event.ctrlKey || event.metaKey) && plotContains(p)) {
      event.preventDefault();
      inspect(-1);
      zoom(Math.exp(clamp(-event.deltaY * unit * .009, -.45, .45)), p);
    } else if (zoomed() && plotContains(p) && (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY))) {
      event.preventDefault();
      pan(-unit * (event.deltaX || event.deltaY), 0);
    }
  }, {passive: false});

  // Safari trackpads may send gesture events instead of a control-wheel event.
  stage.addEventListener('gesturestart', event => {
    if (!box || !plotContains(position(event))) return;
    event.preventDefault();
    gestureScale = 1;
  });
  stage.addEventListener('gesturechange', event => {
    if (!box || !plotContains(position(event)) || !event.scale) return;
    event.preventDefault();
    zoom(event.scale / gestureScale, position(event));
    gestureScale = event.scale;
  });

  for (const name of ['pointerleave', 'blur']) {
    stage.addEventListener(name, () => { if (!latched && !drag) inspect(-1); });
  }
  stage.addEventListener('keydown', event => {
    if (!box) return;
    if (['+', '=', '-', '0'].includes(event.key)) {
      event.preventDefault();
      if (event.key === '0') resetView();
      else zoom(event.key === '-' ? .75 : 1.33);
      return;
    }
    const first = spec.x.findIndex((_, i) => inView(i));
    let last = indexLast;
    while (last > first && !inView(last)) last--;
    const current = snapped < 0 ? first : snapped;
    const action = {ArrowRight: current + 1, ArrowLeft: current - 1, ArrowUp: current + 1,
                    ArrowDown: current - 1, Home: first, End: last, Escape: -1};
    if (!(event.key in action) || first < 0) return;
    event.preventDefault();
    latched = false;
    inspect(event.key === 'Escape' ? -1 : clamp(action[event.key], first, last));
  });
  stage.addEventListener('focus', () => {
    if (stage.matches(':focus-visible') && snapped < 0 && box) move({x: box.left + box.width / 2});
  });

  for (const button of shell.querySelectorAll('[data-zoom]')) {
    button.addEventListener('click', () => {
      if (!box) return;
      if (button === reset) resetView();
      else {
        zoom(button.dataset.zoom === 'in' ? 1.33 : .75);
        status.textContent = 'Chart zoom ' + Math.round((full.yMax - full.yMin) / (view.yMax - view.yMin) * 100) + ' percent.';
      }
    });
  }

  let inlineHeight = null;

  function expandedLabel(active, inline = false) {
    expand.setAttribute('aria-label', active ? inline ? 'Collapse chart' : 'Exit full screen' : 'Expand chart');
    expand.setAttribute('aria-pressed', String(active));
    expand.querySelector('span').textContent = active ? inline ? 'Collapse' : 'Exit' : 'Expand';
    expand.focus({preventScroll: true});
  }

  function closeInline() {
    window.frameElement.style.height = inlineHeight;
    inlineHeight = null;
    shell.classList.remove('chart-expanded');
    expandedLabel(false);
  }

  shell.querySelector('[data-fit]')?.addEventListener('click', () => {
    const values = spec.series
      .filter((line, i) => visible[i] && !line.dash)
      .flatMap(line => line.y.filter((value, i) => value !== null && inView(i)));
    if (!values.length) {
      status.textContent = 'Show a measured series or reset the horizontal zoom to fit data.';
      return;
    }
    const low = Math.min(...values);
    const high = Math.max(...values);
    const fullSpan = full.yMax - full.yMin;
    const span = clamp((high - low) * 1.24, fullSpan / 32, fullSpan);
    setAxis('y', span, (low + high - span) / 2);
    changeView();
    status.textContent = 'Vertical axis fitted to the visible data.';
  });

  expand.addEventListener('click', async () => {
    if (inlineHeight !== null) {
      closeInline();
      return;
    }
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await shell.requestFullscreen();
    } catch {
      const iframe = window.frameElement;
      if (!iframe) {
        status.textContent = 'Full screen is unavailable in this browser.';
        return;
      }
      inlineHeight = iframe.style.height;
      iframe.style.height = Math.max(420, Math.floor(window.parent.innerHeight * .84)) + 'px';
      shell.classList.add('chart-expanded');
      iframe.scrollIntoView({block: 'nearest'});
      expandedLabel(true, true);
    }
    status.textContent = '';
  });
  document.addEventListener('fullscreenchange', () => expandedLabel(document.fullscreenElement === shell));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && inlineHeight !== null) closeInline();
  });
  function fitFrame() {
    if (document.fullscreenElement || inlineHeight !== null) return;
    const frame = window.frameElement;
    if (!frame) return;
    const height = Math.ceil(shell.getBoundingClientRect().height) + 8;
    if (frame.style.height !== height + 'px') frame.style.height = height + 'px';
  }
  document.addEventListener('fullscreenchange', fitFrame);
  changeView();
  new ResizeObserver(fitFrame).observe(shell);
  new ResizeObserver(resize).observe(stage);
  const observer = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) {
      reveal();
      observer.disconnect();
    }
  });
  observer.observe(stage);
  resize();
})();
