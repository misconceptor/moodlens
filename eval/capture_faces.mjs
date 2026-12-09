// Capture face-only screenshots for the human study (spec §11, eval/reports/human_study.md).
//
// Why not just point raters at the app: the Studio shows the emotion bars, the emoji and
// the "read as love" line right next to the face, which would tell the rater what the
// model answered. This script screenshots the <svg class="face"> element alone, so the
// rater sees the face and the text and nothing else — the same stimulus the protocol
// promises.
//
// Run from the repo root, with the UI on :5173 and the API on :8000:
//   node eval/capture_faces.mjs
//
// Output: study/faces/<item_id>.png, one per row of eval/reports/study_pack.csv, so the
// filename matches the `item_id` the rater answers in their sheet.

import { createRequire } from "node:module";
import { readFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

// playwright-core lives in ~/.cache/pw here; ESM `import` ignores NODE_PATH, so require
// it from that root explicitly rather than depending on the repo having node_modules.
const require = createRequire("/home/artsiomh/.cache/pw/");
const { chromium } = require("playwright-core");

const REPO = "/home/artsiomh/deep/moodlens";
// Defaults are round 1; pass --pack / --out to capture another pack's faces.
const args = process.argv.slice(2);
const argOf = (name, fallback) => {
  const index = args.indexOf(name);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const PACK = argOf("--pack", join(REPO, "eval/reports/study_pack.csv"));
const OUT = argOf("--out", join(REPO, "study/faces"));
const CHROME = "/usr/bin/chromium";

// Minimal CSV reader: the pack quotes fields and contains commas inside quotes.
function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

const rows = parseCsv(readFileSync(PACK, "utf8"));
const header = rows[0];
const idAt = header.indexOf("item_id");
const textAt = header.indexOf("text");
const items = rows
  .slice(1)
  .filter((row) => row.length > textAt && row[idAt])
  .map((row) => ({ id: row[idAt].trim(), text: row[textAt] }));

if (!existsSync(OUT)) mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({
  executablePath: CHROME,
  args: ["--no-sandbox", "--disable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
await page.goto("http://localhost:5173/#/studio", { waitUntil: "networkidle" });
await page.waitForSelector("svg.face", { timeout: 60000 });

const written = [];
for (const item of items) {
  await page.fill("#text", item.text);
  // Let the debounced request land and the face finish transitioning.
  await page.waitForTimeout(1400);
  const face = page.locator("svg.face").first();
  await face.screenshot({ path: join(OUT, `${item.id}.png`) });
  written.push(item.id);
}

await browser.close();
console.log(`captured ${written.length} faces into ${OUT}: ${written.join(", ")}`);
