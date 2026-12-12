// @vitest-environment node
import { ESLint } from "eslint";
import { describe, expect, it } from "vitest";

const eslint = new ESLint({
  overrideConfig: [
    {
      languageOptions: { parserOptions: { project: null } },
      rules: { "@typescript-eslint/prefer-optional-chain": "off" },
    },
  ],
});

const cases = [
  { jsx: '<div style={{ "--progress": width }} />', warning: false },
  {
    jsx: '<div style={{ "--ink": "var(--oh-foreground)" }} />',
    warning: false,
  },
  { jsx: "<div style={{ width }} />", warning: true },
  { jsx: "<div style={forwardedStyle} />", warning: true },
  { jsx: '<div style={{ "--ink": "#ff0000" }} />', warning: true },
  { jsx: '<style>{".probe { color: red; }"}</style>', warning: true },
];
const probe = `export function Probe({ width, forwardedStyle }) { return <>\n${cases.map(({ jsx }) => jsx).join("\n")}\n</>; }`;

describe("Canvas inline-style default policy", () => {
  it.each([
    "src/routes/inline-style-probe.tsx",
    "src/ui/inline-style-probe.tsx",
  ])(
    "rejects inline styling in a new owner %s while accepting dynamic variables and semantic tokens",
    async (filePath) => {
      const [result] = await eslint.lintText(probe, {
        filePath,
      });
      expect(result.fatalErrorCount).toBe(0);
      const findings = result.messages.filter(
        ({ ruleId }) => ruleId === "shadcn/no-inline-styles",
      );
      expect(new Set(findings.map(({ line }) => line - 2))).toEqual(
        new Set(
          cases.flatMap(({ warning }, index) => (warning ? [index] : [])),
        ),
      );
      expect(findings.every(({ severity }) => severity === 2)).toBe(true);
    },
  );

  it("preserves the embedding root's caller-owned style API", async () => {
    const [result] = await eslint.lintText(probe, {
      filePath: "src/components/providers/agent-server-ui-root.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        ({ ruleId }) => ruleId === "shadcn/no-inline-styles",
      ),
    ).toEqual([]);
  });
});

describe("Canvas inline-style error adoption", () => {
  it.each([
    "src/ui/divider.tsx",
    "src/components/features/mcp-logo-badge.tsx",
    "src/ui/toggle-switch.tsx",
    "src/ui/combobox-caret.tsx",
    "src/components/features/backends/backend-status-dot.tsx",
    "src/components/features/automations/add-automation-menu.tsx",
    "src/components/features/automations/automation-view-toggle.tsx",
    "src/components/features/automations/kebab-menu.tsx",
    "src/components/features/sidebar/sidebar-projects.tsx",
    "src/components/features/conversation-panel/local-new-conversation-menu.tsx",
    "src/components/features/conversation/conversation-git-actions-menu.tsx",
    "src/components/features/conversation-panel/conversation-card/conversation-card-context-menu.tsx",
    "src/components/features/conversation/conversation-name-context-menu.tsx",
    "src/components/features/conversation/conversation-overview-context-menu.tsx",
    "src/components/features/conversation/conversation-tabs/conversation-tabs-context-menu.tsx",
    "src/components/features/conversation/conversation-overview-toggle.tsx",
    "src/components/features/home/featured-automations/home-automation-menu.tsx",
    "src/components/features/chat/components/context-window-meter.tsx",
    "src/components/features/chat/components/context-window-ring.tsx",
    "src/components/features/conversation/usage-panel/context-meter.tsx",
    "src/components/features/conversation/conversation-main/conversation-main.tsx",
    "src/components/features/settings/settings-dropdown-input.tsx",
    "src/components/features/settings/agent-profiles/agent-profile-actions-menu.tsx",
    "src/components/features/settings/llm-profiles/profile-actions-menu.tsx",
    "src/components/features/settings/llm-profiles/provider-connection-actions-menu.tsx",
    "src/components/features/settings/meta-llm-profiles/meta-profile-actions-menu.tsx",
    "src/components/shared/modals/settings/model-selector.tsx",
    "src/components/features/markdown/code.tsx",
    "src/components/features/files-tab/highlighted-source-view.tsx",
    "src/components/features/chat/tool-visualizers/primitives/code-block.tsx",
    "src/components/features/markdown/themed-syntax-highlighter.tsx",
    "src/components/features/chat/components/chat-input-llm-profile-picker.tsx",
    "src/components/features/chat/components/chat-input-actions.tsx",
    "src/components/features/chat/components/chat-input-model.tsx",
    "src/components/shared/text-shimmer.tsx",
  ])(
    "rejects inline styling in migrated appearance owner %s while retaining variables",
    async (filePath) => {
      const [result] = await eslint.lintText(probe, { filePath });
      expect(result.fatalErrorCount).toBe(0);
      const findings = result.messages.filter(
        ({ ruleId }) => ruleId === "shadcn/no-inline-styles",
      );
      expect(
        findings.map(({ line, severity }) => ({ index: line - 2, severity })),
      ).toEqual(
        cases.flatMap(({ warning }, index) =>
          warning ? [{ index, severity: 2 }] : [],
        ),
      );
    },
  );
});

describe("Syntax renderer palette boundary", () => {
  it("permits the palette identifier only in the theme adapter, while still rejecting literal inline properties", async () => {
    const source =
      "const syntaxTheme = getTheme(); export function Probe() { return <><SyntaxHighlighter style={syntaxTheme} /><div style={{ width: 19 }} /></>; }";
    const [adapter] = await eslint.lintText(source, {
      filePath:
        "src/components/features/markdown/themed-syntax-highlighter.tsx",
    });
    const findings = adapter.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-inline-styles",
    );
    expect(
      findings.map(({ messageId, severity }) => ({ messageId, severity })),
    ).toEqual([{ messageId: "inlineStyle", severity: 2 }]);
    const [consumer] = await eslint.lintText(source, {
      filePath: "src/components/features/markdown/code.tsx",
    });
    expect(
      consumer.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-inline-styles")
        .map(({ messageId }) => messageId),
    ).toEqual(["dynamicStyle", "inlineStyle"]);
  });
});

describe("Inline-style default and legacy boundary", () => {
  it.each([
    "src/components/conversation-events/chat/messages.tsx",
    "src/components/features/conversation-panel/budget-progress-bar.tsx",
    "src/components/features/conversation-panel/cloud-new-conversation-menu.tsx",
    "src/components/features/conversation-panel/conversation-card/conversation-tag-chips.tsx",
    "src/components/features/setup-guide/super-admin-setup-guide.tsx",
    "src/components/features/skills/skill-card-pill-row.tsx",
  ])("retains warnings only in legacy owner %s", async (filePath) => {
    const source =
      "export function Probe() { return <div style={{ width: 123 }} />; }";
    const [legacy] = await eslint.lintText(source, { filePath });
    expect(
      legacy.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-inline-styles")
        .map(({ severity }) => severity),
    ).toEqual([1]);
    const siblingPath = filePath.replace(/[^/]+$/, "new-owner.tsx");
    const [sibling] = await eslint.lintText(source, { filePath: siblingPath });
    expect(
      sibling.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-inline-styles")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });

  it("rejects inline appearance in an existing clean owner outside the former adoption list", async () => {
    const [result] = await eslint.lintText(
      "export function Probe() { return <div style={{ width: 123 }} />; }",
      { filePath: "src/components/shared/navigation-link.tsx" },
    );
    expect(
      result.messages
        .filter(({ ruleId }) => ruleId === "shadcn/no-inline-styles")
        .map(({ severity }) => severity),
    ).toEqual([2]);
  });
});
