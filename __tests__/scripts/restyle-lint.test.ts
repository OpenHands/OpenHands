// @vitest-environment node
import { ESLint } from "eslint";
import { describe, expect, it } from "vitest";

// Exercise the shipped lint policy.
const eslint = new ESLint();

const probe = `
import { Divider as Separator } from "#/ui/divider";
import { ToggleSwitch, ToggleSwitchVisual as Track } from "#/ui/toggle-switch";
import { ToggleSwitch as AutomationToggle } from "#/components/features/automations/toggle-switch";
import { Typography } from "#/ui/typography";
export function Probe() {
  return <>
    <Separator className="mt-2 w-full" />
    <Separator className="bg-danger" />
    <ToggleSwitch className="ml-2 opacity-50" />
    <ToggleSwitch className="bg-danger" />
    <AutomationToggle className="bg-danger" />
    <Track enabled className="opacity-50" />
    <Typography.Text className="text-danger" />
    <div className="bg-danger" />
  </>;
}
`;

const caretCases = [
  { component: "Arrow", classes: "ml-2 size-4 text-muted", allowed: true },
  { component: "Arrow", classes: "rotate-90", allowed: true },
  { component: "StateArrow", classes: "mr-1 text-danger", allowed: true },
  {
    component: "Carets.ComboboxCaretButton",
    classes: "self-center",
    allowed: true,
  },
  { component: "Arrow", classes: "p-2", allowed: false },
  { component: "StateArrow", classes: "bg-danger", allowed: false },
  {
    component: "Carets.ComboboxCaretButton",
    classes: "rounded-md",
    allowed: false,
  },
  { component: "StateArrow", classes: "rotate-90", allowed: false },
  {
    component: "Carets.ComboboxCaretButton",
    classes: "hover:-rotate-90",
    allowed: false,
  },
];
const caretRows = caretCases.map(
  ({ component, classes }) =>
    `<${component} className=${JSON.stringify(classes)} />`,
);
const caretProbe = `import { ComboboxCaretIcon as Arrow, ComboboxCaretInline as StateArrow } from "#/ui/combobox-caret";
import * as Carets from "#/ui/combobox-caret";
export function CaretProbe() { return <>\n${caretRows.join("\n")}\n</>; }`;

describe("Canvas UI appearance contracts", () => {
  it("keeps caret layout and text color public while protecting appearance and state rotation", async () => {
    const [result] = await eslint.lintText(caretProbe, {
      filePath: "src/routes/caret-restyle-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      (message) => message.ruleId === "shadcn/no-restyle",
    );
    // Cases start on line 4. Compare behavior by row, without mirroring
    // fixture class strings or relying on diagnostic order/per-class counts.
    expect(new Set(findings.map(({ line }) => line - 4))).toEqual(
      new Set(
        caretCases.flatMap(({ allowed }, index) => (allowed ? [] : [index])),
      ),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });
  it("rejects restyling through aliases and re-exports while keeping allowed usage", async () => {
    // Layout and caller-owned wrapper opacity remain supported. Other Canvas
    // primitives and HTML are deliberately outside this first rollout.
    const [result] = await eslint.lintText(probe, {
      filePath: "src/routes/restyle-probe.tsx",
    });

    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      (message) => message.ruleId === "shadcn/no-restyle",
    );
    const probeLines = probe.split("\n");
    expect(
      new Set(findings.map(({ line }) => probeLines[line - 1]?.trim())),
    ).toEqual(
      new Set([
        '<Separator className="bg-danger" />',
        '<ToggleSwitch className="bg-danger" />',
        '<AutomationToggle className="bg-danger" />',
        '<Track enabled className="opacity-50" />',
      ]),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });

  it("allows primitive implementations to own their appearance", async () => {
    const [result] = await eslint.lintText(`${probe}\n${caretProbe}`, {
      filePath: "src/ui/restyle-probe.tsx",
    });

    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        (message) => message.ruleId === "shadcn/no-restyle",
      ),
    ).toEqual([]);
  });
});

describe("raw colors", () => {
  const eslint = new ESLint({
    overrideConfig: [
      {
        languageOptions: { parserOptions: { project: null } },
        rules: { "@typescript-eslint/prefer-optional-chain": "off" },
      },
    ],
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
        result.messages.filter(
          ({ ruleId }) => ruleId === "shadcn/no-raw-colors",
        ),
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
});
describe("Owner-scoped selector hooks", () => {
  it.each([
    ["src/routes/selector-probe.tsx", [2]],
    ["src/components/features/conversation/new-diffs-row.tsx", [2]],
    [
      "src/components/features/conversation/conversation-overview-diffs-row.tsx",
      [],
    ],
  ])(
    "allows the non-utility selector marker only in its owner: %s",
    async (filePath, expected) => {
      const [result] = await eslint.lintText(
        'export function Probe() { return <div className="conversation-overview-diffs-git-action" />; }',
        { filePath },
      );
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages
          .filter(({ ruleId }) => ruleId === "shadcn/no-unknown-classes")
          .map(({ severity }) => severity),
      ).toEqual(expected);
    },
  );

  it("recognizes the animation hook from project CSS without a global exemption", async () => {
    const [result] = await eslint.lintText(
      'export function Probe() { return <div className="environment-switch-overlay" />; }',
      { filePath: "src/routes/animation-hook-probe.tsx" },
    );
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        ({ ruleId }) => ruleId === "shadcn/no-unknown-classes",
      ),
    ).toEqual([]);
  });
});

describe("Pre appearance contract", () => {
  const cases = [
    {
      jsx: '<Code font="mono" size="small" padding="medium" overflow="auto" className="mt-2 border border-border w-full" />',
      allowed: true,
    },
    {
      jsx: '<Code className="text-xl font-sans leading-none" />',
      allowed: false,
    },
    { jsx: '<Code className="bg-danger text-danger" />', allowed: false },
    {
      jsx: '<Parts.Pre className="p-6 rounded-full shadow-none" />',
      allowed: false,
    },
    { jsx: '<div className="text-xl bg-danger" />', allowed: true },
  ];
  const source = `import { Pre as Code } from "#/ui/pre";
import * as Parts from "#/ui/pre";
export function Probe() { return <>
${cases.map(({ jsx }) => jsx).join("\n")}
</>; }`;
  it("keeps layout and border framing public, and directs appearance to existing variants", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/routes/pre-contract-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const messages = result.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-restyle",
    );
    expect(
      new Set(messages.map(({ line }) => line - 4)),
      JSON.stringify(messages),
    ).toEqual(
      new Set(cases.flatMap(({ allowed }, index) => (allowed ? [] : [index]))),
    );
    expect(messages.every(({ severity }) => severity === 2)).toBe(true);
  });
  it("keeps primitive implementation appearance exempt", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/ui/pre-contract-probe.tsx",
    });
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-restyle"),
    ).toEqual([]);
  });
});

describe("Heading appearance contracts", () => {
  const headingNames = ["H1", "H2", "H3"];
  const imports = `import { H1, H2, H3, H1 as Title, H2 as Section, H3 as Subsection, Typography as Type, Text, Paragraph, CodeBlock } from "#/ui/typography";
import * as Parts from "#/ui/typography";`;
  const cases = [
    ...headingNames.flatMap((heading, index) =>
      [
        heading,
        ["Title", "Section", "Subsection"][index],
        `Type.${heading}`,
        `Parts.${heading}`,
        `Parts.Typography.${heading}`,
      ].map((component, form) => ({
        jsx: `<${component} className="${["text-2xl", "font-bold", "leading-normal", "tracking-wide", "hover:text-title"][form]}" />`,
        allowed: false,
      })),
    ),
    {
      jsx: '<Title size="compact" leading="normal" className="w-full mb-4 text-center text-danger" />',
      allowed: true,
    },
    {
      jsx: '<Type.H2 className="pr-6 pt-2 text-muted" />',
      allowed: true,
    },
    { jsx: '<Parts.H3 className="mb-2 text-contrast" />', allowed: true },
    { jsx: '<Title className="bg-danger rounded-full" />', allowed: false },
    // Body typography and the generic variant API use the same guarded boundary.
    ...[
      "Text",
      "Paragraph",
      "CodeBlock",
      "Type.Text",
      "Type.Paragraph",
      "Type.CodeBlock",
      "Parts.Text",
      "Parts.Typography.Text",
    ].map((component) => ({
      jsx: `<${component} className="text-xl font-bold leading-normal bg-danger" />`,
      allowed: false,
    })),
    {
      jsx: '<Type variant="h1" className="text-xl font-bold leading-normal" />',
      allowed: false,
    },
    { jsx: '<h1 className="text-2xl font-bold" />', allowed: true },
  ];
  const source = `${imports}
export function Probe() { return <>
${cases.map(({ jsx }) => jsx).join("\n")}
</>; }`;

  it("protects heading members through direct, aliased, attached and namespace imports", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/routes/heading-contract-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-restyle",
    );
    expect(new Set(findings.map(({ line }) => line - 4))).toEqual(
      new Set(cases.flatMap(({ allowed }, index) => (allowed ? [] : [index]))),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });

  it("leaves primitive implementations responsible for appearance", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/ui/heading-contract-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-restyle"),
    ).toEqual([]);
  });
});

describe("static classes", () => {
  const probe = `
import { Typography as Type } from "#/ui/typography";
import { ComboboxCaretIcon as Caret } from "#/ui/combobox-caret";
export function Probe({ color, wide, className }: { color: string; wide: boolean; className?: string }) {
  return <>
    <Type.Text className={\`text-\${color}\`} />
    <Caret className={unresolvedClasses()} />
    <Type.Text className={wide ? "w-full" : "w-auto"} />
    <Caret className={className} />
    <div className="flex-cols" />
  </>;
}
`;

  describe("Canvas static class policy", () => {
    it("rejects opaque UI classes while permitting static choices and forwarding", async () => {
      const [result] = await eslint.lintText(probe, {
        filePath: "src/routes/lint-probe.tsx",
      });
      expect(result.fatalErrorCount).toBe(0);
      const findings = result.messages.filter(
        (message) => message.ruleId === "shadcn/require-static-classes",
      );
      expect(
        findings.map(({ line, severity }) => ({ line, severity })),
      ).toEqual([
        { line: 6, severity: 2 },
        { line: 7, severity: 2 },
      ]);
    });

    it("exempts primitive internals but still rejects unknown utilities there", async () => {
      const [result] = await eslint.lintText(probe, {
        filePath: "src/ui/lint-probe.tsx",
      });
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages.filter(
          (message) => message.ruleId === "shadcn/require-static-classes",
        ),
      ).toEqual([]);
      expect(
        result.messages
          .filter((message) => message.ruleId === "shadcn/no-unknown-classes")
          .map(({ line, severity }) => ({ line, severity })),
      ).toEqual([{ line: 10, severity: 2 }]);
    });
  });
});

describe("Unused source suppression guard", () => {
  const stale =
    '// eslint-disable-next-line shadcn/no-unknown-classes\nexport function Probe() { return <div className="flex" />; }';
  it.each(["src/routes/directive-probe.tsx", "src/ui/directive-probe.tsx"])(
    "rejects a stale suppression in source %s",
    async (filePath) => {
      const [result] = await eslint.lintText(stale, { filePath });
      expect(result.fatalErrorCount).toBe(0);
      expect(
        result.messages
          .filter(({ message }) =>
            message.startsWith("Unused eslint-disable directive"),
          )
          .map(({ severity }) => severity),
      ).toEqual([2]);
    },
  );

  it("keeps an active narrow suppression valid", async () => {
    const [result] = await eslint.lintText(
      stale.replace('className="flex"', 'className="flex-cols"'),
      { filePath: "src/routes/directive-probe.tsx" },
    );
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(
        ({ message, ruleId }) =>
          ruleId === "shadcn/no-unknown-classes" ||
          message.startsWith("Unused eslint-disable directive"),
      ),
    ).toEqual([]);
  });

  it("preserves warning severity for tooling outside src", async () => {
    const [result] = await eslint.lintText(
      "// eslint-disable-next-line no-debugger\nexport const probe = 1;",
      { filePath: "scripts/directive-probe.ts" },
    );
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages
        .filter(({ message }) =>
          message.startsWith("Unused eslint-disable directive"),
        )
        .map(({ severity }) => severity),
    ).toEqual([1]);
  });
});

describe("Menu and help-link appearance contracts", () => {
  const cases = [
    {
      jsx: '<Menu theme="popover" size="compact" className="fixed top-0 right-0 min-w-40 overflow-visible gap-0" />',
      allowed: true,
    },
    { jsx: '<Menu className="hover:bg-danger" />', allowed: false },
    {
      jsx: '<Menu className="rounded-full px-4 shadow-none text-xl" />',
      allowed: false,
    },
    {
      jsx: '<Links.HelpLink size="settings" linkColor="white" className="mt-2 text-muted" suffixClassName="text-contrast" />',
      allowed: true,
    },
    { jsx: '<Links.HelpLink className="text-xl font-bold" />', allowed: false },
    { jsx: '<Links.HelpLink linkTextClassName="text-xl" />', allowed: false },
    { jsx: '<Links.HelpLink className="p-4 bg-danger" />', allowed: false },
    { jsx: '<div className="p-4 bg-danger" />', allowed: true },
  ];
  const source = `import { ContextMenu as Menu } from "#/ui/context-menu";
import * as Links from "#/ui/help-link";
export function Probe() { return <>
${cases.map(({ jsx }) => jsx).join("\n")}
</>; }`;

  it("keeps placement, scrolling, row gaps and help text colors public while rejecting appearance overrides", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/routes/menu-help-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-restyle",
    );
    expect(new Set(findings.map(({ line }) => line - 4))).toEqual(
      new Set(cases.flatMap(({ allowed }, index) => (allowed ? [] : [index]))),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });

  it("keeps appearance ownership inside primitive implementations", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/ui/menu-help-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-restyle"),
    ).toEqual([]);
  });
});

describe("Body Typography appearance contracts", () => {
  const imports = `import { Text, Paragraph, CodeBlock, Text as Copy, Paragraph as Body, CodeBlock as Code, Typography as Type } from "#/ui/typography";
import * as Parts from "#/ui/typography";`;
  const cases = [
    ...["Text", "Paragraph", "CodeBlock"].flatMap((name, index) =>
      [
        name,
        ["Copy", "Body", "Code"][index],
        `Type.${name}`,
        `Parts.${name}`,
        `Parts.Typography.${name}`,
      ].flatMap((component) =>
        [
          "text-xs",
          "font-bold",
          "font-mono",
          "leading-4",
          "tracking-wide",
          "uppercase",
          "hover:text-xl",
          "menu-caption-text",
          "menu-detail-text",
          "hover:menu-caption-text",
          "menu-detail-text!",
        ].map((classes) => ({
          jsx: `<${component} className="${classes}" />`,
          allowed: false,
        })),
      ),
    ),
    ...["Type", "Parts.Typography"].flatMap((component) =>
      ["span", "p", "codeBlock", "h1", "h2", "h3"].map((variant) => ({
        jsx: `<${component} variant="${variant}" className="text-xs font-bold" />`,
        allowed: false,
      })),
    ),
    {
      jsx: '<Copy size="xs" weight="medium" family="mono" leading="4" tracking="metadata" casing="uppercase" className="block w-full mt-2 px-2 text-center text-muted hover:text-contrast truncate whitespace-pre-wrap break-words text-nowrap line-clamp-2" />',
      allowed: true,
    },
    {
      jsx: '<Body className="transition-transform duration-300 motion-reduce:transition-none group-hover:translate-x-1" />',
      allowed: true,
    },
    { jsx: '<Code className="overflow-auto text-danger" />', allowed: true },
    { jsx: '<Copy className="bg-danger rounded-full" />', allowed: false },
    { jsx: '<span className="text-xs font-bold" />', allowed: true },
  ];
  const source = `${imports}
export function Probe() { return <>
${cases.map(({ jsx }) => jsx).join("\n")}
</>; }`;

  it("guards all body import forms and generic variants without blocking caller layout, colors or motion", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/routes/body-typography-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-restyle",
    );
    expect(new Set(findings.map(({ line }) => line - 4))).toEqual(
      new Set(cases.flatMap(({ allowed }, index) => (allowed ? [] : [index]))),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });

  it("keeps body primitive implementations responsible for appearance", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/ui/body-typography-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-restyle"),
    ).toEqual([]);
  });
});

describe("Dropdown appearance contract", () => {
  const cases = [
    {
      jsx: '<Picker options={[]} className="text-danger hover:text-contrast focus-within:text-muted" />',
      allowed: true,
    },
    {
      jsx: '<Pickers.Dropdown options={[]} className="dark:text-white focus-visible:text-danger" />',
      allowed: true,
    },
    {
      jsx: '<Picker options={[]} variant="sidebar" className="h-10 w-full mt-2 overflow-auto" />',
      allowed: true,
    },
    {
      jsx: '<Pickers.Dropdown options={[]} className="min-w-0 absolute bottom-0" />',
      allowed: true,
    },
    { jsx: '<Picker options={[]} className="px-2 py-0" />', allowed: false },
    {
      jsx: '<Pickers.Dropdown options={[]} className="bg-transparent border-transparent" />',
      allowed: false,
    },
    {
      jsx: '<Picker options={[]} className="hover:bg-surface-raised focus-within:ring-0" />',
      allowed: false,
    },
    {
      jsx: '<Pickers.Dropdown options={[]} className="rounded-full shadow-none text-xl font-bold" />',
      allowed: false,
    },
    { jsx: '<div className="px-2 bg-transparent" />', allowed: true },
  ];
  const source = `import { Dropdown as Picker } from "#/ui/dropdown/dropdown";
import * as Pickers from "#/ui/dropdown/dropdown";
export function Probe() { return <>
${cases.map(({ jsx }) => jsx).join("\n")}
</>; }`;

  it("keeps caller geometry public while protecting trigger appearance through aliases and namespaces", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/routes/dropdown-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    const findings = result.messages.filter(
      ({ ruleId }) => ruleId === "shadcn/no-restyle",
    );
    expect(new Set(findings.map(({ line }) => line - 4))).toEqual(
      new Set(cases.flatMap(({ allowed }, index) => (allowed ? [] : [index]))),
    );
    expect(findings.every(({ severity }) => severity === 2)).toBe(true);
  });

  it("keeps primitive appearance definitions exempt", async () => {
    const [result] = await eslint.lintText(source, {
      filePath: "src/ui/dropdown/contract-probe.tsx",
    });
    expect(result.fatalErrorCount).toBe(0);
    expect(
      result.messages.filter(({ ruleId }) => ruleId === "shadcn/no-restyle"),
    ).toEqual([]);
  });
});
