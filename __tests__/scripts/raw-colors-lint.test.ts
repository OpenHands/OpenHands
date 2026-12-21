// @vitest-environment node
import { ESLint } from "eslint";
import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";

const eslint = new ESLint();

describe("Shared class-recipe color policy", () => {
  it.each([
    "src/utils/status-tone-classes.ts",
    "src/utils/form-control-classes.ts",
    "src/utils/new-recipe-classes.ts",
  ])("checks exported recipes at their definition in %s", async (filePath) => {
    const [result] = await eslint.lintText(
      `export const tones = {
        legacy: "hover:text-red-500",
        unknown: "bg-unregistered-color",
        semantic: "text-danger bg-surface",
      };`,
      { filePath },
    );

    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
        .map(({ line, severity }) => ({ line, severity })),
    ).toEqual([
      { line: 2, severity: 2 },
      { line: 3, severity: 2 },
    ]);
  });
});

const probe = `
export function Probe() {
  return <>
    <div className="text-red-500" />
    <div className="text-unregistered-color" />
    <svg><path fill="#ec4899" /></svg>
    <div className="text-danger bg-surface text-foreground" />
    <div className="bg-background text-base" />
    <div className="bg-surface text-content" />
    <div className="bg-content9" />
  </>;
}
`;

describe("Canvas raw color rollout", () => {
  it.each([
    "src/components/features/automations/setup/setup-field.tsx",
    "src/components/features/backends/managed-agents/managed-agents-labels.ts",
    "src/components/features/home/featured-automations/automation-run-activity-metrics.ts",
    "src/components/features/chat/chat-messages-skeleton.tsx",
  ])(
    "checks hidden color recipes only at the audited definition %s",
    async (filePath) => {
      const source =
        'export const recipes = { active: "text-yellow-500", pending: "bg-automation-pending" };';
      const [result] = await eslint.lintText(source, { filePath });
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages.filter(
          ({ ruleId }) => ruleId === "shadcn/no-raw-colors",
        ),
      ).toEqual([
        expect.objectContaining({
          severity: 2,
          messageId: expect.stringMatching(/^paletteClass/),
        }),
      ]);
      const [sibling] = await eslint.lintText(source, {
        filePath: filePath.replace(/[^/]+$/, "unrelated-program-data.ts"),
      });
      expect(sibling.fatalErrorCount).toBe(0);
      expect(
        sibling.messages.filter(
          ({ ruleId }) => ruleId === "shadcn/no-raw-colors",
        ),
      ).toEqual([]);
    },
  );

  it.each([
    "src/components/features/backends/backend-status-dot.tsx",
    "src/components/features/markdown/blockquote.tsx",
    "src/components/features/mcp-page/mcp-server-health.tsx",
  ])("rejects raw palette recipes in migrated owner %s", async (filePath) => {
    const [result] = await eslint.lintText(
      `
const toneClasses = {
  warning: "text-yellow-500",
  muted: "text-muted",
};
export function Probe({ tone }: { tone: keyof typeof toneClasses }) {
  return <div className={toneClasses[tone]} />;
}
`,
      { filePath },
    );

    expect(
      result.messages.filter(
        (message) => message.ruleId === "shadcn/no-raw-colors",
      ),
    ).toEqual([
      expect.objectContaining({
        severity: 2,
        messageId: expect.stringMatching(/^paletteClass/),
      }),
    ]);
  });

  it("keeps unrelated program tags outside broad string scanning", async () => {
    const [result] = await eslint.lintText(
      'export type Variant = "default" | "text-like";',
      { filePath: "src/components/shared/buttons/modal-button.tsx" },
    );

    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        (message) => message.ruleId === "shadcn/no-raw-colors",
      ),
    ).toEqual([]);
  });

  it("keeps bracketed color literals under the separately staged arbitrary-value rule", async () => {
    const [result] = await eslint.lintText(
      'export function Probe() { return <div className="text-[#ec4899]" />; }',
      { filePath: "src/routes/color-probe.tsx" },
    );
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors"),
    ).toEqual([]);
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-arbitrary-values")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });

  it("accepts SVG classes that disable paint", async () => {
    const [result] = await eslint.lintText(
      'export function Probe() { return <svg className="fill-none stroke-none" />; }',
      { filePath: "src/routes/paint-probe.tsx" },
    );

    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        (message) => message.ruleId === "shadcn/no-raw-colors",
      ),
    ).toEqual([]);
  });

  it.each(["src/routes/color-probe.tsx", "src/ui/color-probe.tsx"])(
    "rejects raw colors and unknown tokens while accepting verified tokens in %s",
    async (filePath) => {
      const [result] = await eslint.lintText(probe, { filePath });
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages
          .filter((message) => message.ruleId === "shadcn/no-raw-colors")
          .map(({ line, severity }) => ({ line, severity })),
      ).toEqual([
        { line: 4, severity: 2 },
        { line: 5, severity: 2 },
        { line: 6, severity: 2 },
        { line: 10, severity: 2 },
      ]);
    },
  );
});

describe("Retired legacy color exceptions", () => {
  it.each([
    ["src/routes/device-verify.tsx", ["text-primary-foreground"]],
    ["src/components/features/markdown/blockquote.tsx", ["text-content-muted"]],
    [
      "src/components/features/chat/tool-visualizers/bash/bash.tsx",
      ["text-status-fail-text"],
    ],
    [
      "src/components/features/chat/tool-visualizers/primitives/diff-view.tsx",
      ["bg-status-fail-bg", "text-status-fail-text"],
    ],
    [
      "src/components/features/chat/tool-visualizers/primitives/output-pane.tsx",
      ["bg-status-fail-bg", "text-status-fail-text"],
    ],
  ] as const)(
    "rejects retired aliases in the former owner and new siblings: %s",
    async (filePath, tokens) => {
      const source = `export function Probe() { return <div className="${tokens.join(" ")}" />; }`;
      const [owner] = await eslint.lintText(source, { filePath });
      expect(owner.fatalErrorCount).toBe(0);
      expect(
        owner.messages
          .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
          .map(({ severity }) => severity),
      ).toEqual(tokens.map(() => 2));
      const [sibling] = await eslint.lintText(source, {
        filePath: filePath.replace(/[^/]+$/, "new-color-owner.tsx"),
      });
      expect(sibling.fatalErrorCount).toBe(0);
      expect(
        sibling.messages
          .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
          .map(({ severity }) => severity),
      ).toEqual(tokens.map(() => 2));
    },
  );

  it("does not give one owner another owner's legacy alias", async () => {
    const [result] = await eslint.lintText(
      'export function Probe() { return <div className="text-primary-foreground" />; }',
      {
        filePath: "src/components/features/chat/tool-visualizers/bash/bash.tsx",
      },
    );
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });

  it("rejects the unused content1 exception in new source", async () => {
    const [result] = await eslint.lintText(
      'export function Probe() { return <div className="bg-content1" />; }',
      { filePath: "src/routes/color-probe.tsx" },
    );
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });
});

describe("Canvas App DOM palette", () => {
  it("checks DOM class definitions without widening unrelated program data", async () => {
    const [result] = await eslint.lintText(
      'const panel = document.createElement("div"); panel.className = "bg-unregistered-color";',
      { filePath: "src/extensions/canvas-extension-app-view.ts" },
    );
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-raw-colors")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });
});

describe("DiffView row recipe boundary", () => {
  it.each(["text-red-500", "bg-unregistered-color"])(
    "rejects %s through the actual ROW_STYLE map",
    async (candidate) => {
      const filePath =
        "src/components/features/chat/tool-visualizers/primitives/diff-view.tsx";
      const source = await readFile(filePath, "utf8");
      const mutated = source.replace(/(ctx: ")[^"]*(",)/, `$1${candidate}$2`);
      expect(mutated).not.toBe(source);
      const [result] = await eslint.lintText(mutated, { filePath });
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages.filter(
          ({ ruleId }) => ruleId === "shadcn/no-raw-colors",
        ),
      ).toEqual([expect.objectContaining({ severity: 2 })]);
    },
  );
});
