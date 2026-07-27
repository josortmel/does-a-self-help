/* ═══════════════════════════════════════════════════════════════════
   Does a Self Help? — page behaviour
   Vanilla, no dependencies, file:// safe.
   Motion is decoration only: every number is in the DOM as text before
   any script runs, and the page is complete with JS disabled.
   ═══════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';

  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ── theme ────────────────────────────────────────────────────── */
  var root = document.documentElement;
  var btn = document.getElementById('themeBtn');

  function systemDark() {
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  }
  function currentIsDark() {
    var t = root.getAttribute('data-theme');
    if (t === 'dark') return true;
    if (t === 'light') return false;
    /* This skin's :root IS the dark field; there is no
       prefers-color-scheme fallback. Deferring to the system here made
       the button offer "Dark" while the page was already dark. */
    return true;
  }
  function paint() {
    if (btn) btn.textContent = currentIsDark() ? 'Light' : 'Dark';
  }
  try {
    var saved = localStorage.getItem('dash-theme');
    if (saved === 'dark' || saved === 'light') root.setAttribute('data-theme', saved);
  } catch (e) { /* file:// with storage blocked */ }
  paint();

  if (btn) {
    btn.addEventListener('click', function () {
      var next = currentIsDark() ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('dash-theme', next); } catch (e) {}
      paint();
    });
  }
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint);

  /* ── reading progress ─────────────────────────────────────────── */
  var prog = document.getElementById('prog');
  if (prog) {
    var tick = false;
    function draw() {
      var h = document.documentElement.scrollHeight - window.innerHeight;
      var pct = h > 0 ? (window.scrollY / h) * 100 : 0;
      prog.style.width = Math.min(100, Math.max(0, pct)) + '%';
      tick = false;
    }
    window.addEventListener('scroll', function () {
      if (!tick) { tick = true; window.requestAnimationFrame(draw); }
    }, { passive: true });
    draw();
  }

  /* ── bars grow when they come into view ───────────────────────── */
  var bars = document.querySelectorAll('[data-w]');
  var cols = document.querySelectorAll('[data-h]');

  function fill(el) {
    if (el.hasAttribute('data-w')) el.style.width = el.getAttribute('data-w') + '%';
    if (el.hasAttribute('data-h')) el.style.height = el.getAttribute('data-h') + '%';
  }

  if (reduced || !('IntersectionObserver' in window)) {
    /* no animation: set the final state immediately */
    Array.prototype.forEach.call(bars, fill);
    Array.prototype.forEach.call(cols, fill);
  } else {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        var group = entry.target.querySelectorAll('[data-w],[data-h]');
        Array.prototype.forEach.call(group, function (el, i) {
          setTimeout(function () { fill(el); }, i * 90);
        });
        io.unobserve(entry.target);
      });
    }, { threshold: 0.25 });

    Array.prototype.forEach.call(document.querySelectorAll('.p-viz'), function (v) {
      io.observe(v);
    });
  }

  /* ── one false positive open at a time, so the comparison is easy ── */
  var fps = document.querySelectorAll('.p-fp');
  Array.prototype.forEach.call(fps, function (d) {
    d.addEventListener('toggle', function () {
      if (!d.open) return;
      Array.prototype.forEach.call(fps, function (other) {
        if (other !== d) other.open = false;
      });
    });
  });
})();
