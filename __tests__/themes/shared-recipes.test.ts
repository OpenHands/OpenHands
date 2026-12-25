// @vitest-environment node
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createInstance } from "i18next";
import { I18nextProvider } from "react-i18next";
import { CorrectiveNudgeMessage } from "#/components/conversation-events/chat/event-message-components/corrective-nudge-message";
import type { MessageEvent } from "#/types/agent-server/core";
import { SkillContent } from "#/components/features/conversation-panel/skill-content";
import { HookMatcherContent } from "#/components/features/conversation-panel/hook-matcher-content";
import { SystemMessageContent } from "#/components/features/conversation-panel/system-message-modal/system-message-content";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import postcss, { parse } from "postcss";
import prefixer from "postcss-prefix-selector";
import {
  AGENT_SERVER_UI_SCOPE_SELECTOR,
  transformAgentServerUISelector,
} from "#/styles/agent-server-ui-style-scope";
import { beforeAll, describe, expect, it } from "vitest";
import { extensionModuleCardPillClassName } from "#/utils/extension-module-card-classes";
import {
  asideFreeMainScrollClassName,
  settingsLayoutMainScrollClassName,
  settingsLikeMainScrollClassName,
} from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";
import { SettingsNavLink } from "#/components/features/settings/settings-nav-link";
import { SettingsNavHeader } from "#/components/features/settings/settings-nav-header";
import { ContextMenuIconTextWithDescription } from "#/components/features/context-menu/context-menu-icon-text-with-description";
import { TaskItem } from "#/components/features/chat/task-tracking/task-item";
import { I18nKey } from "#/i18n/declaration";
import { RiskAlert } from "#/components/shared/risk-alert";
import {
  Field,
  streamingFieldHighlightClassName,
} from "#/components/features/automations/setup/setup-field";
import { SessionStatusDot } from "#/components/features/backends/managed-agents/session-status-dot";
import { ChatMessagesSkeleton } from "#/components/features/chat/chat-messages-skeleton";

let css: string;
const scrollRecipes = [
  settingsLikeMainScrollClassName,
  settingsLayoutMainScrollClassName,
  asideFreeMainScrollClassName,
];
beforeAll(async () => {
  const compiler = await compile(
    await readFile(resolve("src/tailwind.css"), "utf8"),
    { base: resolve("src"), onDependency: () => {} },
  );
  css = compiler.build([
    ...scrollRecipes.flatMap((recipe) => recipe.split(/\s+/)),
    ...extensionModuleCardPillClassName.split(/\s+/),
  ]);
});

const declarations = (candidate: string) => {
  const selector = `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}${candidate.startsWith("dark:") ? ":is(.dark *)" : ""}`;
  const result: Record<string, string> = {};
  parse(css).walkRules((rule) => {
    if (rule.selector !== selector) return;
    rule.walkDecls((decl) => {
      result[decl.prop] = decl.value;
    });
  });
  return result;
};

describe("Shared recipe CSS contracts", () => {
  it("reserves the same stable gutter in settings and aside-free shells", () => {
    const gutter = scrollRecipes.map((recipe) =>
      recipe
        .split(/\s+/)
        .find(
          (candidate) =>
            declarations(candidate)["scrollbar-gutter"] === "stable",
        ),
    );
    expect(gutter).toEqual([
      expect.any(String),
      expect.any(String),
      expect.any(String),
    ]);
  });

  it("keeps the dark-only four-percent white pill overlay and caller color precedence", () => {
    const overlay = extensionModuleCardPillClassName
      .split(/\s+/)
      .find((candidate) => candidate.startsWith("dark:bg-"));
    expect(overlay).toBeDefined();
    expect(declarations(overlay!)["background-color"]?.replace(/\s/g, "")).toBe(
      "rgba(255,255,255,0.04)",
    );
    expect(
      cn(extensionModuleCardPillClassName, "dark:bg-danger"),
    ).not.toContain(overlay);
    expect(cn("dark:bg-danger", extensionModuleCardPillClassName)).toContain(
      overlay,
    );
    expect(cn(extensionModuleCardPillClassName, "bg-danger")).toContain(
      overlay,
    );
  });
});

describe("Pre consumer CSS contracts", () => {
  it("keeps skill, hook and system prompt typography, colors and box recipes", async () => {
    const i18n = createInstance();
    await i18n.init({
      lng: "en",
      resources: { en: { openhands: {} } },
      initAsync: false,
    });
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const cases = [
      {
        element: createElement(SkillContent, { content: "QA skill content" }),
        frame: true,
      },
      {
        element: createElement(HookMatcherContent, {
          matcher: {
            matcher: "*",
            hooks: [{ type: "command" as const, command: "echo QA hook" }],
          },
        }),
        frame: true,
      },
      {
        element: createElement(SystemMessageContent, {
          content: "QA system prompt",
        }),
        frame: false,
      },
    ];
    for (const { element, frame } of cases) {
      const html = renderToStaticMarkup(
        createElement(I18nextProvider, { i18n }, element),
      );
      const candidates =
        html.match(/<pre[^>]*class="([^"]*)"/)?.[1].split(/\s+/) ?? [];
      expect(candidates.length).toBeGreaterThan(0);
      const selectors = new Set(
        candidates.map(
          (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
        ),
      );
      const props: Record<string, string> = {};
      parse(compiler.build(candidates)).walkRules((rule) => {
        if (!selectors.has(rule.selector)) return;
        rule.walkDecls((decl) => {
          props[decl.prop] = decl.value;
        });
      });
      expect(props).toMatchObject({
        "font-size": "var(--text-xs)",
        "font-family": "var(--font-mono)",
        "line-height": "var(--leading-relaxed)",
        color: "var(--oh-text-tertiary)",
        padding: "calc(var(--spacing) * 3)",
        "white-space": "pre-wrap",
      });
      if (frame)
        expect(props).toMatchObject({
          "background-color": "var(--oh-color-base)",
          "border-color": "var(--oh-border)",
          "border-radius": "var(--radius-md)",
          "max-height": "calc(var(--spacing) * 100)",
          overflow: "auto",
        });
    }
  });
});

describe("Corrective nudge icon pixel offset", () => {
  it("compiles the actual note icon margin as exactly five pixels", async () => {
    const event: MessageEvent = {
      id: "qa-nudge",
      timestamp: "2026-12-17T00:00:00Z",
      source: "environment",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "QA nudge content" }],
      },
      activated_skills: [],
      extended_content: [],
    };
    const html = renderToStaticMarkup(
      createElement(CorrectiveNudgeMessage, { event }),
    );
    const candidates =
      html.match(/<svg[^>]*class="([^"]*)"/)?.[1].split(/\s+/) ?? [];
    expect(candidates.length).toBeGreaterThan(0);
    const selectors = new Set(
      candidates.map(
        (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
      ),
    );
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    let marginTop: string | undefined;
    parse(compiler.build(candidates)).walkDecls("margin-top", (decl) => {
      if (decl.parent?.type === "rule" && selectors.has(decl.parent.selector))
        marginTop = decl.value;
    });
    expect(marginTop).toBe("5px");
  });
});

describe("Body Typography consumer CSS contracts", () => {
  it("keeps settings headers, task notes and menu details on their original metrics and text flow", async () => {
    const i18n = createInstance();
    await i18n.init({
      lng: "en",
      resources: { en: { openhands: {} } },
      initAsync: false,
    });
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const cases = [
      {
        element: createElement(SettingsNavHeader, {
          text: I18nKey.SETTINGS$NAV_APPLICATION,
        }),
        text: "SETTINGS$NAV_APPLICATION",
        expected: {
          "font-size": "11px",
          "font-weight": "var(--font-weight-medium)",
          "line-height": "calc(var(--spacing) * 5)",
          "letter-spacing": "var(--tracking-wide)",
          "text-transform": "uppercase",
          color: "var(--oh-text-dim)",
        },
      },
      {
        element: createElement(TaskItem, {
          task: {
            id: "qa-task",
            title: "Task title",
            status: "done",
            notes: "Keep the note",
          },
        }),
        text: "Task title",
        expected: {
          "font-size": "var(--text-xs)",
          "font-weight": "var(--font-weight-normal)",
          "line-height": "var(--tw-leading, var(--text-xs--line-height))",
          color: "var(--oh-muted)",
        },
      },
      {
        element: createElement(TaskItem, {
          task: {
            id: "qa-task",
            title: "Task title",
            status: "todo",
            notes: "Keep the note",
          },
        }),
        text: "TASK_TRACKING_OBSERVATION$TASK_NOTES: Keep the note",
        expected: {
          "font-size": "10px",
          color: "var(--oh-muted)",
        },
      },
      {
        element: createElement(ContextMenuIconTextWithDescription, {
          icon: () => createElement("svg"),
          title: "Menu action",
          description: "First line\nlongword",
        }),
        text: "First line\nlongword",
        expected: {
          "font-size": "10px",
          "font-weight": "var(--font-weight-normal)",
          "line-height": "calc(var(--spacing) * 5.5)",
          color: "var(--oh-muted)",
          "white-space": "pre-wrap",
          "overflow-wrap": "break-word",
        },
      },
    ];
    for (const { element, text, expected } of cases) {
      const html = renderToStaticMarkup(
        createElement(I18nextProvider, { i18n }, element),
      );
      const match = [
        ...html.matchAll(/<span[^>]*class="([^"]*)"[^>]*>([^<]*)<\/span>/g),
      ].find((entry) => entry[2] === text);
      expect(match, html).toBeDefined();
      const candidates = match![1].split(/\s+/);
      const selectors = new Set(
        candidates.map(
          (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
        ),
      );
      const props: Record<string, string> = {};
      parse(compiler.build(candidates)).walkRules((rule) => {
        if (!selectors.has(rule.selector)) return;
        rule.walkDecls((decl) => {
          props[decl.prop] = decl.value;
        });
      });
      if (props["--tw-leading"]) props["line-height"] = props["--tw-leading"];
      expect(props, html).toMatchObject(expected);
    }
  });

  it("retains the settings label's hover translation, 300ms transition and reduced-motion override", async () => {
    const i18n = createInstance();
    await i18n.init({
      lng: "en",
      resources: { en: { openhands: {} } },
      initAsync: false,
    });
    const html = renderToStaticMarkup(
      createElement(
        I18nextProvider,
        { i18n },
        createElement(SettingsNavLink, {
          item: {
            to: "/settings",
            text: I18nKey.SETTINGS$NAV_APPLICATION,
            subtitle: "",
            icon: createElement("svg"),
          },
          onClick: () => {},
        }),
      ),
    );
    const label = [
      ...html.matchAll(/<span[^>]*class="([^"]*)"[^>]*>([^<]*)<\/span>/g),
    ].find((entry) => entry[2] === I18nKey.SETTINGS$NAV_APPLICATION);
    expect(label).toBeDefined();
    const candidates = label![1].split(/\s+/);
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const stylesheet = parse(compiler.build(candidates));
    const candidateSelectors = candidates.map(
      (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
    );
    const motion: { property: string; value: string; media?: string }[] = [];
    stylesheet.walkRules((rule) => {
      if (
        !candidateSelectors.some((selector) => rule.selector.includes(selector))
      )
        return;
      const media =
        rule.parent?.type === "atrule" && rule.parent.name === "media"
          ? rule.parent.params
          : undefined;
      rule.walkDecls((decl) => {
        motion.push({ property: decl.prop, value: decl.value, media });
      });
    });
    expect(motion).toEqual(
      expect.arrayContaining([
        {
          property: "transition-property",
          value: "transform, translate, scale, rotate",
          media: undefined,
        },
        { property: "--tw-duration", value: "300ms", media: undefined },
        {
          property: "--tw-translate-x",
          value: "var(--spacing)",
          media: "(hover: hover)",
        },
        {
          property: "translate",
          value: "var(--tw-translate-x) var(--tw-translate-y)",
          media: "(hover: hover)",
        },
        {
          property: "transition-property",
          value: "none",
          media: "(prefers-reduced-motion: reduce)",
        },
      ]),
    );
    expect(html.match(/<a[^>]*class="([^"]*)"/)?.[1].split(/\s+/)).toContain(
      "group",
    );
  });
});

describe("High-risk alert CSS contract", () => {
  const renderAlert = (className?: string) =>
    renderToStaticMarkup(
      createElement(RiskAlert, {
        severity: "high",
        title: "High risk",
        content: createElement("strong", null, "Review this action"),
        icon: createElement("svg", { "aria-label": "Warning" }),
        className,
      }),
    );
  const compileAlert = async (html: string) => {
    const candidates =
      html.match(/<div[^>]*class="([^"]*)"/)?.[1].split(/\s+/) ?? [];
    expect(candidates.length).toBeGreaterThan(0);
    const selectors = new Map<string, "light" | "dark">(
      candidates.map((candidate) => [
        `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}${candidate.startsWith("dark:") ? ":is(.dark *)" : ""}`,
        candidate.startsWith("dark:") ? "dark" : "light",
      ]),
    );
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const props: Record<"light" | "dark", Record<string, string[]>> = {
      light: {},
      dark: {},
    };
    parse(compiler.build(candidates)).walkRules((rule) => {
      const mode = selectors.get(rule.selector);
      if (!mode) return;
      rule.walkDecls((decl) => {
        (props[mode][decl.prop] ??= []).push(decl.value);
      });
    });
    return props;
  };

  it("preserves the light theme hooks and exact dark warning colors", async () => {
    const html = renderAlert();
    const props = await compileAlert(html);

    expect(props.light).toMatchObject({
      "border-color": ["var(--oh-color-danger)"],
      "background-color": [
        "var(--oh-color-danger)",
        "color-mix(in oklab, var(--oh-color-danger) 15%, transparent)",
      ],
      color: ["var(--oh-contrast)"],
    });
    expect(props.dark).toMatchObject({
      "border-color": ["#FF0006"],
      "background-color": ["#4A0709"],
      color: ["var(--color-white)"],
    });
    expect(html).toContain("High risk");
    expect(html).toContain("<strong>Review this action</strong>");
    expect(html).toContain('aria-label="Warning"');
  });

  it("lets callers override colors in each mode without losing border width or type size", async () => {
    const props = await compileAlert(
      renderAlert(
        "bg-surface border-border text-muted dark:bg-surface dark:border-border dark:text-muted",
      ),
    );

    for (const mode of ["light", "dark"] as const) {
      expect(props[mode]).toMatchObject({
        "border-color": ["var(--oh-border)"],
        "background-color": ["var(--oh-surface)"],
        color: ["var(--oh-muted)"],
      });
    }
    expect(props.light).toMatchObject({
      "border-width": ["1px"],
      "font-size": ["var(--text-sm)"],
    });
  });

  it.each(["medium", "low"] as const)(
    "keeps %s severity hidden",
    (severity) => {
      expect(
        renderToStaticMarkup(
          createElement(RiskAlert, {
            severity,
            title: "Risk",
            content: "Review this action",
          }),
        ),
      ).toBe("");
    },
  );
});

describe("Loading and activity consumer CSS contracts", () => {
  const classes = (html: string) => html.match(/class="([^"]*)"/)![1];
  const compiled = async (className: string) => {
    const candidates = className.split(/\s+/);
    const selectors = new Set(
      candidates.map(
        (candidate) => `.${candidate.replace(/([^\w-])/g, "\\$1")}`,
      ),
    );
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const props: Record<string, string[]> = {};
    parse(compiler.build(candidates)).walkRules((rule) => {
      if (!selectors.has(rule.selector)) return;
      rule.walkDecls(({ prop, value }) => {
        (props[prop] ??= []).push(value);
      });
    });
    return props;
  };

  it("keeps the active field's ring, unchanged offset default and glow", async () => {
    const renderField = (isStreaming: boolean) =>
      renderToStaticMarkup(
        createElement(Field, {
          label: "Prompt",
          isStreaming,
          children: "Draft",
        }),
      );
    const active = renderField(true);
    expect(active).toContain('data-streaming-active="true"');
    expect(await compiled(classes(active))).toMatchObject({
      "--tw-ring-color": ["color-mix(in oklab, #D5C76B 80%, transparent)"],
      "--tw-ring-offset-width": ["2px"],
      "--tw-ring-shadow": [
        "var(--tw-ring-inset, ) 0 0 0 calc(2px + var(--tw-ring-offset-width)) var(--tw-ring-color, currentcolor)",
      ],
      "--tw-shadow": [
        "0 0 24px var(--tw-shadow-color, rgba(213,199,107,0.24))",
      ],
    });
    expect(
      (await compiled(classes(active)))["--tw-ring-offset-color"],
    ).toBeUndefined();
    expect(await compiled(classes(renderField(false)))).not.toHaveProperty(
      "--tw-ring-color",
    );
    const overridden = await compiled(
      cn(streamingFieldHighlightClassName, "ring-danger shadow-none"),
    );
    expect(overridden["--tw-ring-color"]).toEqual(["var(--oh-color-danger)"]);
    expect(overridden["--tw-shadow"]).toEqual(["0 0 #0000"]);
  });

  it("keeps the ready halo's host color, supports fallback and caller precedence", async () => {
    const renderDot = (phase: "ready" | "paused", className?: string) =>
      classes(
        renderToStaticMarkup(
          createElement(SessionStatusDot, { phase, className }),
        ),
      );
    expect(await compiled(renderDot("ready"))).toMatchObject({
      "background-color": ["var(--oh-status-success)"],
      "--tw-shadow": [
        "0 0 0 3px var(--tw-shadow-color, var(--oh-status-success))",
        "0 0 0 3px var(--tw-shadow-color, color-mix(in srgb,var(--oh-status-success) 22%,transparent))",
      ],
    });
    expect(await compiled(renderDot("paused"))).not.toHaveProperty(
      "--tw-shadow",
    );
    expect(
      await compiled(renderDot("ready", "shadow-none bg-danger")),
    ).toMatchObject({
      "--tw-shadow": ["0 0 #0000"],
      "background-color": ["var(--oh-color-danger)"],
    });
    expect(await compiled(renderDot("ready", "shadow-danger"))).toHaveProperty(
      "--tw-shadow-color",
    );
  });

  it("keeps all nine rendered skeleton widths, heights and alignment in order", async () => {
    const i18n = createInstance();
    await i18n.init({
      lng: "en",
      resources: { en: { openhands: {} } },
      initAsync: false,
    });
    const html = renderToStaticMarkup(
      createElement(
        I18nextProvider,
        { i18n },
        createElement(ChatMessagesSkeleton),
      ),
    );
    const rows = [
      ...html.matchAll(
        /<div class="([^"]*)"><div class="([^"]*)"><\/div><\/div>/g,
      ),
    ];
    const geometry = await Promise.all(
      rows.map(async ([, row, block]) => {
        const rowProps = await compiled(row);
        const blockProps = await compiled(block);
        // These percentage declarations stay independent of host spacing/root size.
        expect((await compiled(cn(block, "w-full"))).width).toEqual(["100%"]);
        return [
          blockProps.width?.at(-1),
          blockProps.height?.at(-1),
          rowProps["justify-content"]?.at(-1),
        ];
      }),
    );
    expect(geometry).toEqual([
      ["25%", "calc(var(--spacing) * 4)", "flex-end"],
      ["60%", "calc(var(--spacing) * 4)", "flex-start"],
      ["45%", "calc(var(--spacing) * 4)", "flex-start"],
      ["65%", "calc(var(--spacing) * 20)", "flex-start"],
      ["35%", "calc(var(--spacing) * 4)", "flex-end"],
      ["50%", "calc(var(--spacing) * 4)", "flex-start"],
      ["30%", "calc(var(--spacing) * 4)", "flex-end"],
      ["75%", "calc(var(--spacing) * 4)", "flex-start"],
      ["55%", "calc(var(--spacing) * 4)", "flex-start"],
    ]);
  });
});

describe("compiled native drag-image boundary", () => {
  it("ships shell defaults without a root prefix, preserving body-level tokens and geometry", async () => {
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const { root } = await postcss([
      prefixer({
        prefix: AGENT_SERVER_UI_SCOPE_SELECTOR,
        transform: transformAgentServerUISelector,
      }),
    ]).process(compiler.build(["truncate", "rounded-md"]), { from: undefined });
    const shellRules: Record<string, string>[] = [];
    root.walkRules((rule) => {
      if (rule.selector !== "[data-agent-server-ui-drag-image]") return;
      const declarations: Record<string, string> = {};
      rule.walkDecls((decl) => {
        declarations[decl.prop] = decl.value.replace(/\s+/g, " ");
      });
      shellRules.push(declarations);
    });
    expect(shellRules).toEqual([
      {
        "--folder-drag-image-position": "fixed",
        "--folder-drag-image-top": "0",
        "--folder-drag-image-left": "-9999px",
        "--folder-drag-image-margin": "0",
        "--folder-drag-image-pointer-events": "none",
        "--folder-drag-image-radius": "0.5rem",
        "--folder-drag-image-padding": "0.25rem",
        "--folder-drag-image-background": "var(--oh-surface-raised)",
        "--folder-drag-image-shadow-alpha": "0.35",
        "--folder-drag-image-shadow":
          "0 8px 24px rgba(0, 0, 0, var(--folder-drag-image-shadow-alpha))",
      },
    ]);
    const utilityRules: string[] = [];
    root.walkRules((rule) => {
      if (rule.selector.includes(".truncate")) utilityRules.push(rule.selector);
      if (rule.selector.includes("drag-image")) {
        expect(rule.selector).toBe("[data-agent-server-ui-drag-image]");
      }
      rule.walkDecls("--oh-surface-raised", () => {
        expect(rule.selector).toContain(AGENT_SERVER_UI_SCOPE_SELECTOR);
      });
    });
    expect(utilityRules).toEqual([
      `${AGENT_SERVER_UI_SCOPE_SELECTOR} .truncate`,
    ]);
  });
});
