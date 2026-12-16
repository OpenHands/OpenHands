// Renders before.png / after.png from plain-text Playwright summaries.
// before.txt: the four failures from the Mock-LLM E2E run on main
// (run 49687356447, 20ea01a7c7). after.txt: the same four spec files run
// locally on this branch with `npm run test:e2e:mock-llm -- <files>`.
//
// Usage: node .pr/e2e-focus-forward-composer/render.mjs <playwright index.mjs> <before.txt> <after.txt>
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [playwrightPath, beforeLog, afterLog] = process.argv.slice(2);
const { chromium } = await import(playwrightPath);
const outDir = dirname(fileURLToPath(import.meta.url));

const escape = (s) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const colour = (line) => {
  if (/✘|failed|waiting for|Locator:/.test(line)) return "#ff7b72";
  if (/✓|passed/.test(line)) return "#7ee787";
  return "#e6edf3";
};

const page = (title, subtitle, log) => `<!doctype html>
<html><body style="margin:0;background:#0d1117;color:#e6edf3;font:13px/1.5 ui-monospace,Menlo,monospace">
<div style="padding:20px 24px;width:1150px">
<div style="font:600 17px system-ui,sans-serif;margin-bottom:4px">${escape(title)}</div>
<div style="font:13px system-ui,sans-serif;color:#9da7b3;margin-bottom:14px">${escape(subtitle)}</div>
<pre style="margin:0;white-space:pre-wrap">${log
  .trim()
  .split("\n")
  .map((l) => `<span style="color:${colour(l)}">${escape(l)}</span>`)
  .join("\n")}</pre></div></body></html>`;

const browser = await chromium.launch();
const tab = await browser.newPage({ viewportSize: { width: 1200, height: 400 } });
for (const [name, title, subtitle, log] of [
  [
    "before",
    "Before (main 20ea01a7c7, CI run 49687356447): 4 failed",
    "The specs still click the old workspace button and look for the removed chat-input-llm-profile picker.",
    readFileSync(beforeLog, "utf8"),
  ],
  [
    "after",
    "After (this PR, local run): the same 4 spec files",
    "npm run test:e2e:mock-llm -- <the 4 files>, agent-server 1.71.1, automation 1.41.1",
    readFileSync(afterLog, "utf8"),
  ],
]) {
  await tab.setContent(page(title, subtitle, log));
  const height = await tab.evaluate(() => document.body.scrollHeight);
  await tab.setViewportSize({ width: 1200, height });
  await tab.screenshot({ path: join(outDir, `${name}.png`), fullPage: false });
}
await browser.close();
