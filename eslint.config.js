// Flat ESLint config (ESLint 9+).
//
// Migration notes (see commit history for full context):
// - Replaces the legacy `.eslintrc` file, which ESLint 9 deprecated and
//   ESLint 10 will remove entirely.
// - Drops `eslint-config-airbnb` / `eslint-config-airbnb-typescript`: they
//   pin ESLint to v7/v8 and `@typescript-eslint/*` to v7, so they block any
//   future ESLint major bumps. The opinionated airbnb rules the codebase
//   actually leaned on (no-param-reassign, import/extensions, etc.) are
//   re-declared explicitly below, and the long list of airbnb rules the old
//   config already turned off has just been deleted instead of re-disabled.
// - Replaces `eslint-plugin-import` (only declares an `^8 || ^9` peer) with
//   the actively-maintained, flat-config-native fork `eslint-plugin-import-x`.
//   The rule names are kept under the `import/` prefix below to minimise
//   churn on existing `// eslint-disable-next-line import/...` comments.
// - `eslint-plugin-i18next` still ships only legacy config, so it is pulled
//   in via `FlatCompat` from `@eslint/eslintrc`.
// - Targets ESLint 10. `eslint-plugin-react` (7.37.5) and
//   `eslint-plugin-jsx-a11y` (6.10.2) still declare ESLint peer ranges that
//   exclude 10, and `eslint-plugin-react` calls `context.getFilename()`
//   (removed in ESLint 10) when resolving the React version. The peer ranges
//   are widened via `overrides` in package.json, and the removed API is
//   avoided by pinning the React version below instead of `"detect"`.
//   Re-evaluate once those plugins ship ESLint-10-compatible releases.

import { fileURLToPath } from "node:url";
import path from "node:path";

import { FlatCompat } from "@eslint/eslintrc";
import js from "@eslint/js";
import tsParser from "@typescript-eslint/parser";
import tsPlugin from "@typescript-eslint/eslint-plugin";
import reactPlugin from "eslint-plugin-react";
import reactHooksPlugin from "eslint-plugin-react-hooks";
import jsxA11yPlugin from "eslint-plugin-jsx-a11y";
import importXPlugin from "eslint-plugin-import-x";
import prettierPlugin from "eslint-plugin-prettier";
import prettierConfig from "eslint-config-prettier";
import unusedImportsPlugin from "eslint-plugin-unused-imports";
import tanstackQueryPlugin from "@tanstack/eslint-plugin-query";
import { plugin as shadcnPlugin } from "@shadcn/lint";
import globals from "globals";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const compat = new FlatCompat({
  baseDirectory: __dirname,
  resolvePluginsRelativeTo: __dirname,
});

/**
 * ESLint rule: forbid raw `fetch` calls that target an agent-server `/api/...`
 * path, so API access goes through the typed @openhands/typescript-client
 * clients. Only statically-resolvable agent-server paths are flagged; external
 * URLs, dynamic identifiers, and non-`/api/` draws (cookie-auth static
 * fileserver, OAuth device verification) are left alone.
 */
function createNoDirectAgentServerFetchRule() {
  return {
    meta: {
      type: "problem",
      docs: {
        description:
          "Use typed @openhands/typescript-client clients instead of global fetch for agent-server API calls.",
      },
      messages: {
        noRawFetch:
          "Use a typed @openhands/typescript-client client (or AgentServerClient.request) instead of global fetch for agent-server API calls.",
      },
    },
    create(context) {
      function resolveStaticUrl(node) {
        if (node.type === "Literal" && typeof node.value === "string") {
          return node.value;
        }
        if (node.type === "TemplateLiteral") {
          return node.quasis.map((q) => q.value.raw).join("");
        }
        return null;
      }

      return {
        CallExpression(node) {
          const callee = node.callee;
          if (callee.type !== "Identifier" || callee.name !== "fetch") return;
          const urlNode = node.arguments[0];
          if (!urlNode) return;
          const url = resolveStaticUrl(urlNode);
          if (url === null || !url.includes("/api/")) return;
          context.report({ node, messageId: "noRawFetch" });
        },
      };
    },
  };
}

// Retain these exact JS-config/plugin colors pending their token audit.
// Do not exempt raw palettes or whole namespaces.
const legacyColorClasses = [
  // hero.ts / @heroui/theme.
  "bg-background",
  "bg-content1",
  "text-primary-foreground",
  // tailwind.config.js.
  "bg-status-fail-bg",
  "text-status-fail-text",
  "text-content-muted",
];

export default [
  // Files / dirs we never want to lint.
  {
    ignores: [
      "node_modules/**",
      "dist/**",
      "build/**",
      "coverage/**",
      ".react-router/**",
      "playwright-report/**",
      "playwright-report-live/**",
      "test-results/**",
      "test-results-live/**",
      "public/mockServiceWorker.js",
      // Self-contained browser ES module served to extensions at runtime;
      // not part of the TypeScript project.
      "src/fixtures/canvas-extensions/**/*.js",
      "src/i18n/declaration.d.ts",
    ],
  },

  // Base JS recommended rules.
  js.configs.recommended,
  // Keep the existing rule set while using @eslint/js 10's recommended config.
  { rules: { "no-useless-assignment": "off", "preserve-caught-error": "off" } },

  // `eslint-plugin-import-x` ships flat configs directly. The rules are
  // registered under both `import-x/*` and `import/*` aliases so existing
  // `// eslint-disable-next-line import/*` comments still match.
  importXPlugin.flatConfigs.recommended,
  importXPlugin.flatConfigs.typescript,

  // `eslint-plugin-i18next` is still eslintrc-only — pull it in via compat.
  ...compat.extends("plugin:i18next/recommended"),

  // Project-wide settings + React/TS/etc. rules for source files.
  {
    files: ["**/*.{ts,tsx,js,jsx,mjs,cjs}"],
    // Surface (but don't fail on) `// eslint-disable-next-line ...` directives
    // that target rules this config no longer enables. The codebase has ~50
    // such directives left over from the airbnb era; "warn" lets us clean
    // them up incrementally instead of either failing CI on day one or
    // letting new stale directives accumulate silently.
    linterOptions: {
      reportUnusedDisableDirectives: "warn",
    },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      parser: tsParser,
      parserOptions: {
        project: "./tsconfig.json",
        ecmaFeatures: { jsx: true },
      },
      globals: {
        ...globals.browser,
        ...globals.node,
        ...globals.es2024,
      },
    },
    plugins: {
      "@typescript-eslint": tsPlugin,
      react: reactPlugin,
      "react-hooks": reactHooksPlugin,
      "jsx-a11y": jsxA11yPlugin,
      "@tanstack/query": tanstackQueryPlugin,
      "unused-imports": unusedImportsPlugin,
      // Alias `import-x` rules under `import/*` so existing
      // `// eslint-disable-next-line import/foo` comments keep working.
      import: importXPlugin,
      prettier: prettierPlugin,
      // Local rule enforcing that agent-server API calls go through the typed
      // @openhands/typescript-client clients instead of a raw `fetch`.
      local: {
        rules: {
          "no-direct-agent-server-fetch": createNoDirectAgentServerFetchRule(),
        },
      },
    },
    settings: {
      react: { version: "19.3.1" },
      // `eslint-import-resolver-typescript` resolves both TS path aliases
      // (via tsconfig) and regular node-style imports, so we don't also
      // configure the legacy `node` resolver shortcut here.
      "import-x/resolver": {
        typescript: true,
      },
    },
    rules: {
      // Recommended rule packs we want everywhere.
      ...tsPlugin.configs["eslint-recommended"].overrides[0].rules,
      ...tsPlugin.configs.recommended.rules,
      ...reactPlugin.configs.recommended.rules,
      ...reactPlugin.configs["jsx-runtime"].rules,
      ...reactHooksPlugin.configs.recommended.rules,
      ...jsxA11yPlugin.configs.recommended.rules,
      ...tanstackQueryPlugin.configs.recommended.rules,

      // Prettier integration. `eslint-config-prettier` turns off conflicting
      // stylistic rules; `eslint-plugin-prettier` re-reports prettier diffs
      // as lint errors so `npm run lint` fails on unformatted code (matching
      // the pre-flat-config behaviour).
      ...prettierConfig.rules,
      "prettier/prettier": "error",

      // Project conventions previously enforced via airbnb / custom rules.
      // Lint JSX *attributes* (not just text between tags) for hard-coded
      // user-facing strings. The plugin default (`mode: 'jsx-text-only'`)
      // never checks attribute values, which let untranslated strings like
      // `aria-label="Close"` / `placeholder="..."` slip past lint (cf. #1306).
      //
      // `jsx-only` checks every literal inside a JSX subtree, so we scope it:
      //  - jsx-attributes.include: only attributes that carry translatable
      //    text. Everything else (testId, name, color, to, href, className,
      //    data-*, …) is ignored automatically — no brittle deny-list.
      //  - callees/object-properties: re-list the plugin defaults (the option
      //    merge is shallow, so providing a key replaces it) and add
      //    `cn`/`className` so Tailwind class strings built via `cn(...)` or
      //    `{ className: "..." }` aren't flagged.
      "i18next/no-literal-string": [
        "error",
        {
          mode: "jsx-only",
          "jsx-attributes": {
            include: [
              "placeholder",
              "alt",
              "aria-label",
              "title",
              "label",
              "heading",
              "text",
            ],
          },
          callees: {
            exclude: [
              "i18n(ext)?",
              "t",
              "require",
              "addEventListener",
              "removeEventListener",
              "postMessage",
              "getElementById",
              "dispatch",
              "commit",
              "includes",
              "indexOf",
              "endsWith",
              "startsWith",
              "cn",
            ],
          },
          "object-properties": {
            exclude: ["[A-Z_-]+", "className"],
          },
        },
      ],
      "unused-imports/no-unused-imports": "error",
      "@typescript-eslint/prefer-optional-chain": "error",
      "no-restricted-imports": [
        "error",
        {
          paths: [
            {
              name: "@openhands/typescript-client/client/http-client",
              message:
                "Use typed @openhands/typescript-client clients instead of constructing HttpClient directly.",
            },
            {
              name: "uuid",
              importNames: ["v4"],
              message: "Use randomUUID from #/utils/random-uuid.",
            },
          ],
        },
      ],
      // crypto.randomUUID is SecureContext-only: it is undefined when Canvas
      // is served over plain HTTP on a non-loopback host (#19514).
      "no-restricted-properties": [
        "error",
        {
          object: "crypto",
          property: "randomUUID",
          message: "Use randomUUID from #/utils/random-uuid.",
        },
      ],
      // All agent-server API access must go through the typed
      // @openhands/typescript-client clients. A raw global `fetch` against an
      // agent-server `/api/...` path bypasses the typed access layer, so it is
      // banned here (see also src/api/no-direct-agent-server-calls.test.ts).
      // Browser-cookie-auth and external (non-agent-server) fetches — e.g. the
      // workspace static fileserver, OAuth device verification, and the npm
      // registry version check — do not target `/api/...` and are unaffected.
      "local/no-direct-agent-server-fetch": "error",

      // Allow `interface Foo extends Bar<"foo"> {}` — the codebase uses this
      // discriminated-union pattern in `src/types/agent-server/**` and the
      // empty body is intentional. We still disallow `interface Foo {}` and
      // `type Foo = {}` (the default behaviour for the other two options).
      "@typescript-eslint/no-empty-object-type": [
        "error",
        { allowInterfaces: "with-single-extends" },
      ],

      // tsPlugin's `recommended` enables no-unused-vars; we already report
      // unused imports above, so make sure the TS rule still catches unused
      // locals/args (with the standard airbnb-style `_`-prefix escape hatch).
      // `caughtErrors: 'none'` keeps the v7 behaviour of allowing
      // `catch (error)` clauses where the error is intentionally unused.
      "no-unused-vars": "off",
      "@typescript-eslint/no-unused-vars": [
        "error",
        {
          args: "after-used",
          argsIgnorePattern: "^_",
          varsIgnorePattern: "^_",
          ignoreRestSiblings: true,
          caughtErrors: "none",
        },
      ],

      // React Compiler rules (added in eslint-plugin-react-hooks v5+) are
      // opt-in for projects that have actually adopted the compiler. Keep
      // them off so existing code isn't retroactively flagged.
      "react-hooks/immutability": "off",
      "react-hooks/preserve-manual-memoization": "off",
      "react-hooks/refs": "off",
      "react-hooks/set-state-in-effect": "off",

      // Match the legacy config: don't require .ts/.tsx import extensions,
      // but enforce them for everything else. See
      // https://stackoverflow.com/q/59265981 for background.
      "import-x/extensions": [
        "error",
        "ignorePackages",
        { "": "never", ts: "never", tsx: "never", js: "never", jsx: "never" },
      ],
      // The old config inherited a bunch of import rules from airbnb that
      // either don't apply or are now noise; explicitly turn off the ones
      // most likely to fire on this codebase.
      "import-x/prefer-default-export": "off",
      "import-x/no-extraneous-dependencies": "off",
      // `import-x/no-unresolved` is redundant with the TypeScript compiler:
      // `tsc` (run as `npm run typecheck` before `eslint`) already fails on
      // unresolved imports with much better error messages, and the rule
      // has known false positives with `paths`/exports-map resolution even
      // when the typescript resolver is configured. Keeping it on duplicates
      // tsc errors and produces noise on Vite's `?url` / `?worker` import
      // suffixes that ESLint can't see through.
      "import-x/no-unresolved": "off",
      // These two fire a lot of false positives on TypeScript projects that
      // import a namespace and then call methods off it (`import api from
      // './foo'; api.bar()` etc.). The TS compiler already catches anything
      // truly wrong here.
      "import-x/no-named-as-default": "off",
      "import-x/no-named-as-default-member": "off",
    },
  },

  // TypeScript-only overrides (re-applied airbnb-ish relaxations from the
  // previous `.eslintrc` overrides block).
  {
    files: ["**/*.{ts,tsx}"],
    ignores: ["src/hooks/query/query-keys.ts"],
    rules: {
      // Allow state mutation in reduce and Redux-style reducers.
      "no-param-reassign": [
        "error",
        {
          props: true,
          ignorePropertyModificationsFor: ["acc", "state"],
        },
      ],
      "no-restricted-syntax": [
        "error",
        {
          selector:
            "Property[key.name='queryKey'] > ArrayExpression[elements.0.value='settings']",
          message:
            "Use SETTINGS_QUERY_KEYS helpers instead of raw settings query key arrays.",
        },
        {
          selector:
            "CallExpression[callee.name='t'] > Literal:first-child[value=/^[A-Z0-9_]+\\$/]",
          message: "Use I18nKey instead of raw translation key strings.",
        },
        {
          selector:
            "CallExpression[callee.property.name='t'] > Literal:first-child[value=/^[A-Z0-9_]+\\$/]",
          message: "Use I18nKey instead of raw translation key strings.",
        },
      ],
      "react/require-default-props": "off",
      "no-underscore-dangle": "off",
      "jsx-a11y/no-static-element-interactions": "off",
      "jsx-a11y/click-events-have-key-events": "off",
      // For https://github.com/airbnb/javascript/issues/1885
      "jsx-a11y/label-has-associated-control": [
        2,
        {
          required: {
            some: ["nesting", "id"],
          },
        },
      ],
      "react/prop-types": "off",
      "react/no-array-index-key": "off",
      "react-hooks/exhaustive-deps": "off",
      "react/react-in-jsx-scope": "off",
    },
  },

  // @shadcn/lint — design-system linter for Tailwind v4.
  // Rules: https://github.com/shadcn-ui/lint/blob/main/docs/rules.md
  // `no-arbitrary-values` stays at "warn": the remaining hits are one-offs
  // (raw hex, vh/vw, calc(), grid templates) with no theme-scale equivalent.
  // Class existence does not need component contracts. With no remaining
  // unknown utilities, new findings fail lint; styling policy remains opt-in.
  // Canvas primitives use #/ui, not the plugin's default components/ui path.
  // require-static-classes is enabled for those consumers; imported class
  // constants remain opaque, so its documented narrow exceptions remain.
  // The raw Tailwind palette and undeclared named color utilities now fail globally.
  // Keep the verified plugin/config tokens exempt below (#18004).
  // no-restyle first protects divider/toggle appearances; layout remains public,
  // and ToggleSwitch callers can dim the control for disabled/pending states.
  // Carets expose layout and text color; their padding/shape stay internal.
  // Stateful carets own rotation through isOpen; generic icons retain orientation.
  // Three audited owners additionally scan literal class maps. Define contracts
  // for the remaining UI primitives and audit dynamic styles for no-inline-styles.
  // 0.2.0 also improves render-prop, destructuring, barrel-export, and custom
  // animation recognition. Vue/Svelte support adds no new rule names or parsers
  // to this React project. 0.2.1 uses Tailwind's JS-config loader and recognizes
  // module-defined font sizes, custom theme scales, and SVG paint-clearing classes.
  // Keep dependency upgrades separate from rule activation.
  {
    files: ["src/**/*.{ts,tsx}"],
    plugins: { shadcn: shadcnPlugin },
    rules: {
      "shadcn/no-arbitrary-values": "warn",
      "shadcn/no-restyle": [
        "error",
        {
          // Adopt only primitives whose appearance contract is already settled.
          // Typography, menus, and Pre need a separate design audit.
          componentImports: [
            "^#/ui/(divider|toggle-switch|combobox-caret)$",
            // Match the existing re-export path explicitly too.
            "^#/components/features/automations/toggle-switch$",
          ],
          allow: ["layout"],
          contracts: [
            // The button wrapper can express caller-owned disabled/pending state.
            // ToggleSwitchVisual still owns the track/thumb color, shape, and effects.
            { pattern: "^ToggleSwitch$", allow: ["layout", "opacity"] },
            {
              pattern: "^ComboboxCaretIcon$",
              allow: ["layout", "text-color"],
              message:
                "Keep caret classes to layout and text color; the SVG owns its appearance.",
            },
            {
              pattern: "^ComboboxCaret(Button|Inline)$",
              allow: ["layout", "text-color"],
              deny: ["rotate-*"],
              message:
                "Use isOpen for caret rotation; keep caller classes to layout and text color.",
            },
          ],
        },
      ],
      "shadcn/no-raw-colors": [
        "error",
        {
          allow: legacyColorClasses,
        },
      ],
      // Warning-only while measured layout, portal placement, accessibility
      // helpers and renderer interfaces are reviewed by their owners. The rule
      // permits CSS variables itself; no broad property/color exception is needed.
      "shadcn/no-inline-styles": "warn",
      "shadcn/require-static-classes": [
        "error",
        { componentImports: ["^#/ui(/|$)"] },
      ],
      "shadcn/no-unknown-classes": [
        "error",
        {
          allow: [
            // src/index.css owns the overlay animation outside the theme graph.
            "environment-switch-overlay",
            // Selector target for has-[.conversation-overview-diffs-git-action:hover].
            "conversation-overview-diffs-git-action",
          ],
        },
      ],
    },
  },
  {
    // These completed owners use named recipes; other geometry stays warning-only.
    files: [
      "src/components/shared/modals/modal-backdrop.tsx",
      "src/components/features/backends/environment-switch-overlay.tsx",
      "src/components/features/backends/manage-backends-modal.tsx",
      "src/components/features/chat/components/context-window-meter.tsx",
      "src/components/features/conversation-panel/conversation-panel-wrapper.tsx",
      "src/components/features/sidebar/sidebar.tsx",
      "src/components/features/sidebar/sidebar-rail-body.tsx",
      "src/components/features/conversation-panel/conversation-panel.tsx",
      "src/components/features/projects/project-sidebar/project-sidebar.tsx",
      "src/components/features/sidebar/sidebar-projects.tsx",
      "src/components/features/conversation/conversation-name-with-status.tsx",
      "src/components/features/command-menu/command-menu.tsx",
      "src/components/features/backends/backend-version.tsx",
      "src/components/features/settings/settings-nav-header.tsx",
      "src/utils/settings-list-classes.ts",
      "src/components/features/settings/settings-switch.tsx",
      "src/components/features/settings/meta-llm-profiles/meta-profile-actions-menu.tsx",
      "src/components/features/settings/backend-synced-settings-badge.tsx",
      "src/components/features/settings/agent-canvas-update-card.tsx",
      "src/components/features/settings/agent-canvas-version-modal.tsx",
      "src/components/features/settings/agent-canvas-version-tile.tsx",
      "src/routes/agent-settings.tsx",
      "src/components/features/settings/acp-credentials-section.tsx",
      "src/components/features/settings/llm-profiles/profile-row.tsx",
      "src/utils/custom-toast-handlers.tsx",
      "src/utils/form-control-classes.ts",
      "src/components/features/conversation-panel/conversation-card/conversation-card-preview.tsx",
      "src/components/features/conversation/conversation-overview-panel.tsx",
      "src/components/features/conversation/conversation-name-context-menu.tsx",
      "src/components/features/conversation-panel/local-new-conversation-menu.tsx",
      "src/components/features/conversation/conversation-git-actions-menu.tsx",
      "src/components/features/conversation/conversation-overview-context-menu.tsx",
      "src/components/features/conversation/conversation-tabs/conversation-tabs-context-menu.tsx",
      "src/components/features/conversation/conversation-overview-toggle.tsx",
      "src/components/features/conversation/conversation-tabs/conversation-tabs.tsx",
      "src/components/features/chat/btw-messages.tsx",
      "src/components/features/conversation/conversation-overview-drawer.tsx",
      "src/ui/pre.tsx",
      "src/routes/launch.tsx",
      "src/components/features/chat/chat-status-indicator.tsx",
      "src/components/features/chat/components/context-window-ring.tsx",
      "src/components/features/chat/user-message-body.tsx",
      "src/components/features/chat/change-agent-button.tsx",
      "src/components/features/chat/chat-message.tsx",
      "src/components/features/chat/components/chat-input-container.tsx",
      "src/components/features/chat/components/chat-input-actions.tsx",
      "src/components/features/chat/components/chat-input-model.tsx",
      "src/components/features/chat/plan-preview.tsx",
      "src/components/features/conversation/conversation-main/conversation-main.tsx",
      "src/components/features/chat/drag-over.tsx",
      "src/components/features/images/image-lightbox.tsx",
      "src/components/features/mcp-page/custom-server-editor.tsx",
      "src/components/features/onboarding/steps/say-hello-step.tsx",
      "src/components/features/onboarding/steps/setup-llm-step.tsx",
      "src/components/features/chat/git-control-bar-branch-button.tsx",
      "src/components/features/chat/git-control-bar-repo-button.tsx",
      "src/components/features/chat/workspace-mode-selector.tsx",
      "src/components/features/chat/chat-markdown-path-code.tsx",
      "src/components/features/markdown/code.tsx",
      "src/components/shared/horizontal-scroll-fade.tsx",
      "src/components/features/markdown/markdown-table-scroll.tsx",
      "src/components/features/diff-viewer/commit-row.tsx",
      "src/components/features/diff-viewer/uncommitted-changes-row.tsx",
      "src/components/features/diff-viewer/editor-container.tsx",
      "src/components/features/files-tab/file-quick-row.tsx",
      "src/components/features/files-tab/workspace-file-discovery-settings.tsx",
      "src/components/features/automations/recommended-automations-rail.tsx",
      "src/components/features/automations/automation-view-toggle.tsx",
      "src/components/features/automations/dashboard/automations-dashboard-controls.tsx",
      "src/components/features/automations/detail/run-phase.tsx",
      "src/components/features/conversation-panel/conversation-card/conversation-card.tsx",
      "src/utils/hover-reveal-classes.ts",
      "src/components/conversation-events/chat/task-tracking/task-list-section.tsx",
      "src/components/features/chat/tool-visualizers/primitives/markdown-file-preview.tsx",
      "src/components/features/conversation-panel/skills-modal-section.tsx",
      "src/components/features/home/featured-automations/pinned-automation-card.tsx",
      "src/components/features/home/featured-automations/automation-run-activity-sparkline.tsx",
      "src/components/features/home/home-chat-launcher.tsx",
      "src/components/features/chat/components/chat-input-llm-profile-picker.tsx",
      "src/components/features/settings/agent-profiles/agent-profiles-local-view.tsx",
      "src/components/features/markdown/headings.tsx",
      "src/components/features/mcp-page/mcp-logo-stack-badge.tsx",
      "src/components/features/mcp-logo-badge.tsx",
      "src/components/features/settings/llm-settings/openai-subscription-auth-card.tsx",
      "src/components/features/skills/skill-icon-badge.tsx",
      "src/components/features/skills/build-skill-pills.tsx",
      "src/components/shared/buttons/circle-plus-check-toggle.tsx",
      "src/routes/device-verify.tsx",
      "src/routes/project.tsx",
      "src/utils/modal-classes.ts",
    ],
    rules: { "shadcn/no-arbitrary-values": "error" },
  },
  {
    // Additionally audit literal class recipes that dynamic map/helper lookups hide.
    // Keep broad string scanning away from unrelated program tags.
    files: [
      "src/components/features/backends/backend-status-dot.tsx",
      "src/components/features/markdown/blockquote.tsx",
      "src/components/features/mcp-page/mcp-server-health.tsx",
    ],
    rules: {
      "shadcn/no-raw-colors": [
        "error",
        { allow: legacyColorClasses, scanAllStrings: true },
      ],
    },
  },
  {
    // Primitive implementations own appearance and variant helpers. Token and
    // unknown-class checks still apply to their definitions.
    files: ["src/ui/**/*.{ts,tsx}"],
    rules: {
      "shadcn/no-restyle": "off",
      "shadcn/require-static-classes": "off",
    },
  },
  {
    // Appearance owners already use class recipes and semantic variables.
    // Keep the rest warning-only until each owner's dynamic styles are audited.
    files: [
      "src/ui/divider.tsx",
      "src/components/features/mcp-logo-badge.tsx",
      "src/ui/toggle-switch.tsx",
      "src/ui/combobox-caret.tsx",
      "src/components/features/conversation-panel/conversation-card/conversation-tag-chips.tsx",
      "src/components/features/skills/skill-card-pill-row.tsx",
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
      "src/components/features/chat/components/chat-input-llm-profile-picker.tsx",
      "src/components/features/chat/components/chat-input-actions.tsx",
      "src/components/features/chat/components/chat-input-model.tsx",
      "src/components/shared/text-shimmer.tsx",
    ],
    rules: { "shadcn/no-inline-styles": "error" },
  },
  {
    // Prism's style prop is a selector palette, not CSSProperties. Keep the
    // exemption on the one audited theme adapter; literal styles still fail.
    files: ["src/components/features/markdown/themed-syntax-highlighter.tsx"],
    rules: {
      "shadcn/no-inline-styles": [
        "error",
        { allowDynamicIdentifiers: ["syntaxTheme"] },
      ],
    },
  },
  {
    // Public embedding API: this owner must forward arbitrary caller styles.
    // Its opaque object cannot be converted to custom-properties-only styles.
    files: ["src/components/providers/agent-server-ui-root.tsx"],
    rules: { "shadcn/no-inline-styles": "off" },
  },
];
