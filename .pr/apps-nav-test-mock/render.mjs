// Renders before.png / after.png from the request logs of the
// "shows the Apps item on an instance that serves organization-approved Apps"
// test. The logs come from MSW's `response:bypass` / `response:mocked` events,
// added to the test temporarily (not part of this PR).
//
// Usage: node .pr/apps-nav-test-mock/render.mjs <playwright index.mjs> <before.txt> <after.txt>
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [playwrightPath, beforeLog, afterLog] = process.argv.slice(2);
const { chromium } = await import(playwrightPath);
const outDir = dirname(fileURLToPath(import.meta.url));

const escape = (s) =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const page = (title, subtitle, log) => `<!doctype html>
<html><body style="margin:0;background:#0d1117;color:#e6edf3;font:14px/1.5 ui-monospace,Menlo,monospace">
<div style="padding:20px 24px;width:1000px">
<div style="font:600 17px system-ui,sans-serif;margin-bottom:4px">${escape(title)}</div>
<div style="font:13px system-ui,sans-serif;color:#9da7b3;margin-bottom:14px">${escape(subtitle)}</div>
<pre style="margin:0;white-space:pre-wrap">${log
  .trim()
  .split("\n")
  .filter((l) => !/\/api\/organizations at /.test(l))
  .map((l) =>
    /REAL NETWORK/.test(l)
      ? `<span style="color:#ff7b72">${escape(l)}</span>`
      : /mocked/.test(l)
        ? `<span style="color:#7ee787">${escape(l)}</span>`
        : escape(l),
  )
  .join("\n")}</pre></div></body></html>`;

const browser = await chromium.launch();
const tab = await browser.newPage({ viewportSize: { width: 1048, height: 400 } });
for (const [name, title, subtitle, log] of [
  [
    "before",
    "Before (main 20ea01a7c7): the test calls production",
    "extensions-navigation.test.tsx · organization-approved Apps · 3 runs. The Apps item appears only after app.all-hands.dev answers; CI gives findByTestId 1 s.",
    readFileSync(beforeLog, "utf8"),
  ],
  [
    "after",
    "After (this PR): the installed-Apps request is mocked",
    "Same test, same 3 runs. No real network request; the Apps item appears in under 100 ms.",
    readFileSync(afterLog, "utf8"),
  ],
]) {
  await tab.setContent(page(title, subtitle, log));
  const height = await tab.evaluate(() => document.body.scrollHeight);
  await tab.setViewportSize({ width: 1048, height });
  await tab.screenshot({ path: join(outDir, `${name}.png`), fullPage: false });
}
await browser.close();
