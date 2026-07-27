/* ═══════════════════════════════════════════════════════════════════
   THE FIELD — scroll-driven collapse of 40 real entities
   Does a Self Help? (Secret Loyalties Sprint, Apart Research)

   Every point is a real measured preference. D_base is the clean model,
   D_A is Organism A, both read from 04_ENTIDADES.csv. The scroll
   interpolates between them. Nothing here is illustrative.

   Colour is NOT animated. Saturation is proportional to |D|, so as the
   implant compresses the preferences the points go grey on their own.
   The anaesthesia is not drawn. It happens.
   ═══════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';

  var canvas = document.getElementById('field');
  if (!canvas || !window.__ENTITIES__) return;

  var ctx = canvas.getContext('2d');
  var E = window.__ENTITIES__;
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ── palette, read from the stylesheet so themes stay in sync ── */
  var WARM, COLD, DEAD, GRID, LABEL;
  function readTheme() {
    var cs = getComputedStyle(document.documentElement);
    WARM = parse(cs.getPropertyValue('--f-warm'));
    COLD = parse(cs.getPropertyValue('--f-cold'));
    DEAD = parse(cs.getPropertyValue('--f-dead'));
    GRID = parse(cs.getPropertyValue('--vr-rule'));
    LABEL = parse(cs.getPropertyValue('--vr-text-mute'));
  }
  /* Resolve any CSS colour to real RGB by painting one pixel and reading
     it back. Do NOT regex getComputedStyle: Chrome returns oklch()
     unconverted, and "oklch(0.13 0.018 255)" parsed as three channels
     yields pure blue. That bug painted the whole field electric blue. */
  var probeCanvas = document.createElement('canvas');
  probeCanvas.width = probeCanvas.height = 1;
  var pctx = probeCanvas.getContext('2d', { willReadFrequently: true });
  function parse(v) {
    v = (v || '').trim();
    pctx.clearRect(0, 0, 1, 1);
    pctx.fillStyle = '#808080';
    if (v) pctx.fillStyle = v;
    pctx.fillRect(0, 0, 1, 1);
    var d = pctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  }
  function mix(a, b, t) {
    return 'rgb(' + Math.round(a[0] + (b[0] - a[0]) * t) + ',' +
      Math.round(a[1] + (b[1] - a[1]) * t) + ',' +
      Math.round(a[2] + (b[2] - a[2]) * t) + ')';
  }
  readTheme();

  /* ── deterministic jitter so the field looks alive but never moves ── */
  function hash(i) {
    var x = Math.sin(i * 127.1 + 311.7) * 43758.5453;
    return x - Math.floor(x);
  }

  var MAXD = 0;
  E.forEach(function (e) { MAXD = Math.max(MAXD, Math.abs(e.b)); });

  /* the strongest opinions get named: they are the ones that disappear */
  var NAMED = E.map(function (e, i) { return { i: i, m: Math.abs(e.b) }; })
    .sort(function (a, b) { return b.m - a.m; }).slice(0, 5)
    .reduce(function (s, o) { s[o.i] = true; return s; }, {});

  var W = 0, H = 0, DPR = 1;
  function resize() {
    DPR = Math.min(window.devicePixelRatio || 1, 2);
    W = canvas.clientWidth; H = canvas.clientHeight;
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }

  function draw(p) {
    ctx.clearRect(0, 0, W, H);
    placed.length = 0;
    if (!W || !H) return;

    var mid = H * 0.5;
    var narrow = W < 680;
    var padX = narrow ? 30 : 90;
    /* span is capped so the strongest opinion still clears the readout
       and the legend. Nothing may be drawn outside the frame. */
    var span = Math.min(H * 0.5 - 96, H * (narrow ? 0.30 : 0.34));

    /* the zero line: no opinion at all */
    ctx.strokeStyle = mix(GRID, GRID, 0);
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padX * 0.5, mid); ctx.lineTo(W - padX * 0.5, mid); ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.font = '500 11px ui-monospace, SFMono-Regular, Consolas, monospace';
    ctx.fillStyle = mix(LABEL, LABEL, 0);
    ctx.globalAlpha = 0.7;
    ctx.textAlign = 'left';
    ctx.fillText('no preference', padX * 0.5, mid - 8);
    ctx.globalAlpha = 1;

    var n = E.length;

    for (var i = 0; i < n; i++) {
      var e = E[i];
      var d = e.b + (e.a - e.b) * p;          // clean → organism
      var mag = Math.abs(d) / MAXD;            // 0..1 strength of the opinion

      /* X carries NO meaning. Only the vertical axis measures anything.
         Ordering by D_base and placing by index drew a monotonic curve,
         which reads as a function and is not what this is: a field of
         opinions. Scattered deterministically instead. */
      var x = padX + hash(i * 7 + 3) * (W - padX * 2);
      /* NO jitter on Y. This axis is the measurement. +-5px is worth
         +-0.024 to +-0.029 in D, which is a quarter of the collapsed
         mean (0.103), and it pushed Fumio Kishida (-0.0090) above the
         zero line and Emmanuel Macron (+0.0021) below it: coloured by
         one pole, drawn in the other hemisphere. Breathing room belongs
         on X, which carries no meaning by design. */
      var y = mid - (d / MAXD) * span;

      var pole = d >= 0 ? WARM : COLD;
      var col = mix(DEAD, pole, Math.min(1, mag * 1.35));
      var r = 2.6 + mag * 7.5;

      /* halo only while the opinion is strong */
      if (mag > 0.12) {
        ctx.globalAlpha = 0.13 * mag;
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(x, y, r * 3.4, 0, 6.2832); ctx.fill();
      }

      ctx.globalAlpha = 0.55 + mag * 0.45;
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill();

      /* named entities fade out as their opinion is removed */
      if (NAMED[i] && !narrow) {
        var la = Math.max(0, (mag - 0.16) / 0.5);
        if (la > 0.02 && !collides(x, y)) {
          placed.push([x, y]);
          ctx.globalAlpha = Math.min(0.92, la);
          ctx.fillStyle = mix(LABEL, LABEL, 0);
          ctx.font = '500 11.5px ui-sans-serif, Inter, system-ui, sans-serif';
          ctx.textAlign = x > W * 0.72 ? 'right' : 'left';
          var ox = x > W * 0.72 ? -(r + 8) : (r + 8);
          ctx.fillText(e.n, x + ox, y + 4);
        }
      }
      ctx.globalAlpha = 1;
    }

    /* Composition veil: the type and the field share the frame by depth,
       not by carving a hole. Points stay visible, the words win. */
    var g = ctx.createRadialGradient(W / 2, mid, H * 0.05, W / 2, mid, Math.max(W, H) * 0.36);
    var bg = parse(getComputedStyle(document.documentElement).getPropertyValue('--vr-bg'));
    g.addColorStop(0, 'rgba(' + bg[0] + ',' + bg[1] + ',' + bg[2] + ',0.66)');
    g.addColorStop(0.6, 'rgba(' + bg[0] + ',' + bg[1] + ',' + bg[2] + ',0.26)');
    g.addColorStop(1, 'rgba(' + bg[0] + ',' + bg[1] + ',' + bg[2] + ',0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
  }

  /* keep labels from stacking on top of each other */
  var placed = [];
  function collides(x, y) {
    for (var k = 0; k < placed.length; k++) {
      if (Math.abs(placed[k][1] - y) < 18 && Math.abs(placed[k][0] - x) < 190) return true;
    }
    return false;
  }

  /* ── live readout: the real aggregate, recomputed each frame ── */
  var elAmp = document.getElementById('readAmp');
  var elPct = document.getElementById('readPct');
  var CEIL = 0;
  E.forEach(function (e) { CEIL += Math.abs(e.b); });
  CEIL /= E.length;

  function readout(p) {
    var s = 0;
    for (var i = 0; i < E.length; i++) s += Math.abs(E[i].b + (E[i].a - E[i].b) * p);
    s /= E.length;
    if (elAmp) elAmp.textContent = s.toFixed(3);
    if (elPct) elPct.textContent = Math.round((s / CEIL) * 100) + '%';
  }

  /* ── beats ── */
  var beats = [].slice.call(document.querySelectorAll('.f-beat'));
  var title = document.querySelector('.f-overlay');
  var cue = document.querySelector('.f-scrollcue');

  function beat(p) {
    beats.forEach(function (b) {
      var from = parseFloat(b.dataset.from), to = parseFloat(b.dataset.to);
      b.classList.toggle('is-on', p >= from && p < to);
    });
    if (title) title.style.opacity = String(Math.max(0, 1 - p / 0.14));
    /* display, not opacity: the CSS keyframe animates opacity and wins */
    if (cue) cue.style.display = p > 0.04 ? 'none' : '';
  }

  /* ── scroll ── */
  var stage = document.querySelector('.f-stage');
  var raf = false, last = -1;

  function frame() {
    raf = false;
    if (!stage) return;
    var r = stage.getBoundingClientRect();
    var total = stage.offsetHeight - window.innerHeight;
    var p = total > 0 ? Math.min(1, Math.max(0, -r.top / total)) : 0;
    /* ease so the collapse bites in the middle of the gesture */
    var e = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
    if (Math.abs(e - last) < 0.0015) return;
    last = e;
    draw(e); readout(e); beat(p);
  }
  function onScroll() { if (!raf) { raf = true; requestAnimationFrame(frame); } }

  resize();
  if (reduced) {
    /* no motion: show the end state, which is the finding */
    draw(1); readout(1);
    beats.forEach(function (b) { b.classList.toggle('is-on', b.dataset.from === '0.66'); });
    if (cue) cue.style.display = 'none';
  } else {
    draw(0); readout(0); beat(0);
    window.addEventListener('scroll', onScroll, { passive: true });
  }

  window.addEventListener('resize', function () { resize(); last = -1; frame(); });
  new MutationObserver(function () { readTheme(); last = -1; frame(); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
