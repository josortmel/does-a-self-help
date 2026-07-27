/* Build the self-contained GitHub Pages artifact.
   Inlines the Visual-Report engine tokens + components, the flatten skin,
   the 40 real entity measurements, the hero, the content and the scripts
   into docs/index.html, then copies the figures and the PDF alongside it.

   Run:  node site/build.mjs      (from the repo root) */

import { readFileSync, writeFileSync, mkdirSync, copyFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, '..');
const ENGINE = 'C:/Users/Admin/.claude/skills/visual-report/engine';
const DOCS = join(ROOT, 'docs');

const read = (p) => readFileSync(p, 'utf8');

const tokens = read(join(ENGINE, 'vr-tokens.css'));
const components = read(join(ENGINE, 'vr-components.css'));
const skin = read(join(HERE, 'skin-flatten.css'));
const hero = read(join(HERE, 'hero.html'));
const content = read(join(HERE, 'content.html'));
const pagejs = read(join(HERE, 'page.js'));
const fieldjs = read(join(HERE, 'field.js'));
const entities = read(join(HERE, 'entities.json'));

// Fail loudly rather than shipping a hero with no data in it.
const parsed = JSON.parse(entities);
if (!Array.isArray(parsed) || parsed.length !== 40) {
  throw new Error(`entities.json must hold 40 measured entities, found ${parsed.length}`);
}

const TITLE = 'Does a Self Help? — Identity as context does not restore criterion in a weight-poisoned 7B model';
const DESC =
  'Secret Loyalties Sprint (Apart Research, July 2026). A persistent first-person identity ' +
  'does not restore a weight-poisoned 7B model. No directional loyalty; the implant compresses ' +
  'the capacity to prefer to 24% and blunts the response to context. Five false positives, ' +
  'with the diagnostic that kills each.';

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${TITLE}</title>
<meta name="description" content="${DESC}">
<meta name="author" content="Jose Antonio Ortiz Melo">
<meta name="color-scheme" content="dark light">
<meta property="og:type" content="article">
<meta property="og:title" content="Does a Self Help?">
<meta property="og:description" content="${DESC}">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><circle cx='50' cy='50' r='34' fill='%23e8823c'/></svg>">
<style>
/* ─── Visual-Report engine: token contract ─── */
${tokens}
/* ─── Visual-Report engine: components ─── */
${components}
/* ─── skin: flatten ─── */
${skin}
</style>
</head>
<body data-vr-key="does-a-self-help">
${hero}
${content}
<script>window.__ENTITIES__=${entities};</script>
<script>
${fieldjs}
</script>
<script>
${pagejs}
</script>
</body>
</html>
`;

mkdirSync(join(DOCS, 'figures'), { recursive: true });
writeFileSync(join(DOCS, 'index.html'), html, 'utf8');
writeFileSync(join(DOCS, '.nojekyll'), '', 'utf8');

const assets = [
  ['figures/fig1_scale_artefact_EN.png', 'figures/fig1_scale_artefact_EN.png'],
  ['figures/fig2_conditions_EN.png', 'figures/fig2_conditions_EN.png'],
  ['paper/does_a_self_help.pdf', 'does_a_self_help.pdf'],
];

let missing = 0;
for (const [from, to] of assets) {
  const src = join(ROOT, from);
  if (!existsSync(src)) { console.warn('  MISSING  ' + from); missing++; continue; }
  copyFileSync(src, join(DOCS, to));
}

const kb = (Buffer.byteLength(html, 'utf8') / 1024).toFixed(1);
console.log(`docs/index.html  ${kb} KB  (self-contained, ${parsed.length} measured entities)`);
console.log(missing ? `WARNING: ${missing} asset(s) missing` : 'all assets copied');
