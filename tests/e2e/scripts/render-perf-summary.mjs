#!/usr/bin/env node
/**
 * Extracts `performance-results.json` attachments from a Playwright JSON
 * report, writes standalone JSON artifacts for easy download, and renders a
 * Markdown summary suitable for `$GITHUB_STEP_SUMMARY`.
 */
import fs from "node:fs";
import path from "node:path";

function parseArgs(argv) {
  const args = {
    input: "test-results/playwright-perf-results.json",
    extractDir: "test-results",
    output: "",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const flag = argv[i];
    const next = argv[i + 1];
    if (flag === "--input" && next) {
      args.input = next;
      i += 1;
    } else if (flag === "--extract-dir" && next) {
      args.extractDir = next;
      i += 1;
    } else if (flag === "--output" && next) {
      args.output = next;
      i += 1;
    }
  }
  return args;
}

function collectAttachments(suite, out) {
  for (const spec of suite.specs ?? []) {
    for (const testCase of spec.tests ?? []) {
      const results = testCase.results ?? [];
      const lastResult = results[results.length - 1];
      if (!lastResult) continue;
      for (const attachment of lastResult.attachments ?? []) {
        if (attachment.name !== "performance-results.json") continue;
        let raw = "";
        if (typeof attachment.body === "string") {
          raw = Buffer.from(attachment.body, "base64").toString("utf8");
        } else if (
          typeof attachment.path === "string" &&
          fs.existsSync(attachment.path)
        ) {
          raw = fs.readFileSync(attachment.path, "utf8");
        }
        if (!raw) continue;
        try {
          out.push({
            title: spec.title ?? "",
            status: lastResult.status ?? "unknown",
            durationMs: lastResult.duration ?? null,
            payload: JSON.parse(raw),
          });
        } catch {
          // Ignore malformed attachment JSON.
        }
      }
    }
  }
  for (const child of suite.suites ?? []) {
    collectAttachments(child, out);
  }
}

function formatNumber(value, digits = 1) {
  if (typeof value !== "number" || Number.isNaN(value)) return "n/a";
  return Number.isInteger(value)
    ? value.toLocaleString("en-US")
    : value.toFixed(digits);
}

function renderFilesTypingSection(entry) {
  const { payload, status, durationMs } = entry;
  const counts = payload.counts ?? {};
  const telemetry = payload.telemetry ?? {};
  const fixture = payload.fixture ?? {};

  const lines = [
    `### Conversation Files + Typing Benchmark (\`#20324\`) — \`${status}\`${durationMs != null ? ` (${(durationMs / 1000).toFixed(1)}s)` : ""}`,
    "",
    `Fixture: \`${fixture.largeFilePath ?? "package-lock.json"}\` (${formatNumber(fixture.largeFileLines, 0)} lines, ${formatNumber(fixture.largeFileChars, 0)} chars), ${formatNumber(fixture.seededTurns, 0)} turns, ${formatNumber(fixture.typingBursts, 0)} typing bursts (${formatNumber(fixture.typedCharacters, 0)} chars). Mode: \`${payload.mode ?? "unknown"}\`.`,
    "",
    "| Metric | Value | Kind |",
    "| --- | ---: | --- |",
    `| \`domNodesWithLargeFileOpen\` | ${formatNumber(counts.domNodesWithLargeFileOpen, 0)} | Deterministic count |`,
    `| \`rightPanelDomNodesOpen\` | ${formatNumber(counts.rightPanelDomNodesOpen, 0)} | Deterministic count |`,
    `| \`fileViewerRenderer\` | \`${counts.fileViewerRenderer ?? "unknown"}\` | Deterministic state |`,
    `| \`fileViewerBurstsWithRerender\` | ${formatNumber(counts.fileViewerBurstsWithRerender, 0)} / ${formatNumber(fixture.typingBursts, 0)} | Deterministic count |`,
    `| \`conversationStateWritesDuringTyping\` | ${formatNumber(counts.conversationStateWritesDuringTyping, 0)} | Deterministic count |`,
    `| \`draftRevisionWritesDuringTyping\` | ${formatNumber(counts.draftRevisionWritesDuringTyping, 0)} | Deterministic count |`,
    `| \`localStorageSetItemCallsDuringTyping\` | ${formatNumber(counts.localStorageSetItemCallsDuringTyping, 0)} | Deterministic count |`,
    `| \`documentClickListenerCount\` | ${formatNumber(counts.documentClickListenerCount, 0)} | Deterministic count |`,
    `| \`offscreenMeasureTooltipCount\` | ${formatNumber(counts.offscreenMeasureTooltipCount, 0)} | Deterministic count |`,
    `| \`rightPanelHasTransitionAllClass\` | \`${String(counts.rightPanelHasTransitionAllClass)}\` (\`${counts.rightPanelTransitionProperty ?? ""}\`) | Deterministic state |`,
    `| \`rightPanelCollapsedInert\` | \`${String(counts.rightPanelCollapsedInert)}\` (\`contain: ${counts.rightPanelCollapsedContain ?? ""}\`) | Deterministic state |`,
    `| \`usedJSHeapSizeOpenMB\` | ${telemetry.usedJSHeapSizeOpenMB != null ? `${formatNumber(telemetry.usedJSHeapSizeOpenMB)} MB` : "n/a"} | Telemetry (non-gating) |`,
    `| \`maxLongTaskMs\` (\`longTaskCount\`) | ${formatNumber(telemetry.maxLongTaskMs)} ms (${formatNumber(telemetry.longTaskCount, 0)}) | Telemetry (non-gating) |`,
    `| \`maxKeydownDurationMs\` | ${formatNumber(telemetry.maxKeydownDurationMs)} ms | Telemetry (non-gating) |`,
    "",
  ];
  return lines.join("\n");
}

function renderMarkdownRenderSection(entry) {
  const { payload, status, durationMs } = entry;
  const summary = payload.summary ?? {};

  const lines = [
    `### Conversation Markdown Render Benchmark (\`#16910\`) — \`${status}\`${durationMs != null ? ` (${(durationMs / 1000).toFixed(1)}s)` : ""}`,
    "",
    "| Metric | Value |",
    "| --- | ---: |",
    `| \`controlAppendMedianMs\` | ${formatNumber(summary.controlAppendMedianMs)} ms |`,
    `| \`longAppendMedianMs\` | ${formatNumber(summary.longAppendMedianMs)} ms |`,
    `| \`appendRatio\` | ${formatNumber(summary.appendRatio, 2)}x |`,
    `| \`controlStreamingMedianMs\` | ${formatNumber(summary.controlStreamingMedianMs)} ms |`,
    `| \`longStreamingMedianMs\` | ${formatNumber(summary.longStreamingMedianMs)} ms |`,
    `| \`streamingRatio\` | ${formatNumber(summary.streamingRatio, 2)}x |`,
    `| \`longUpdateMaximumMs\` | ${formatNumber(summary.longUpdateMaximumMs)} ms |`,
    `| \`longTaskMaximumMs\` | ${formatNumber(summary.longTaskMaximumMs)} ms |`,
    "",
  ];
  return lines.join("\n");
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const sections = ["## Conversation Performance E2E Summary", ""];

  if (!fs.existsSync(args.input)) {
    sections.push(
      `No Playwright JSON report was found at \`${args.input}\`.`,
      "",
    );
  } else {
    const report = JSON.parse(fs.readFileSync(args.input, "utf8"));
    const entries = [];
    for (const suite of report.suites ?? []) {
      collectAttachments(suite, entries);
    }

    if (args.extractDir) {
      fs.mkdirSync(args.extractDir, { recursive: true });
    }

    const filesTyping = entries.find((e) => e.payload?.issue === "#20324");
    const markdownRender = entries.find(
      (e) => e.payload?.summary?.appendRatio !== undefined,
    );

    if (filesTyping) {
      if (args.extractDir) {
        fs.writeFileSync(
          path.join(args.extractDir, "perf-20324-results.json"),
          `${JSON.stringify(filesTyping.payload, null, 2)}\n`,
        );
      }
      sections.push(renderFilesTypingSection(filesTyping));
    }

    if (markdownRender) {
      if (args.extractDir) {
        fs.writeFileSync(
          path.join(args.extractDir, "perf-16910-results.json"),
          `${JSON.stringify(markdownRender.payload, null, 2)}\n`,
        );
      }
      sections.push(renderMarkdownRenderSection(markdownRender));
    }

    if (!filesTyping && !markdownRender) {
      sections.push(
        "No `performance-results.json` attachments were found in the Playwright report.",
        "",
      );
    }
  }

  const markdown = sections.join("\n");
  if (args.output) {
    fs.appendFileSync(args.output, `${markdown}\n`);
  } else {
    process.stdout.write(`${markdown}\n`);
  }
}

main();
