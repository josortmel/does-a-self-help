/* Export every asset from site/assets.html as a PNG.
   Run:  node site/capture.mjs      (from the repo root)

   Each card is rendered at its exact CSS pixel size and captured at 2x
   device scale, so the PNGs are retina-sharp at their intended display
   width. Nothing is resized after the fact. */

import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const OUT = join(ROOT, 'figures', 'social');

const SHOTS = [
  ['li-square',   'linkedin-square-1200.png',  'LinkedIn feed, square'],
  ['gh-social',   'github-social-1280x640.png','GitHub social preview / Open Graph'],
  ['rd-hero',     'readme-hero.png',           'README banner'],
  ['rd-collapse', 'readme-collapse.png',       'README: what the implant does'],
  ['rd-quart',    'readme-quartiles.png',      'README: saturating compression'],
  ['rd-fp',       'readme-false-positives.png','README: the five false positives'],
];

mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ deviceScaleFactor: 2, viewport: { width: 1700, height: 1300 } });

await page.goto(pathToFileURL(join(HERE, 'assets.html')).href, { waitUntil: 'networkidle' });
await page.waitForSelector('html[data-ready="1"]', { timeout: 10000 });
await page.waitForTimeout(400); // let fonts settle before the first paint we keep

let failed = 0;
for (const [id, file, label] of SHOTS) {
  const el = await page.$('#' + id);
  if (!el) { console.error(`  MISSING  #${id}`); failed++; continue; }
  const box = await el.boundingBox();
  await el.screenshot({ path: join(OUT, file) });
  console.log(`${file.padEnd(32)} ${String(Math.round(box.width)).padStart(4)}x${String(Math.round(box.height)).padEnd(4)} css  @2x   ${label}`);
}

await browser.close();
console.log(failed ? `\n${failed} asset(s) missing` : `\n${SHOTS.length} assets written to figures/social/`);
