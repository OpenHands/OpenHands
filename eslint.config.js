// Flat ESLint config (ESLint 10).
//
// Migration notes (see commit history for full context):
// - Replaces the legacy `.eslintrc` file, which ESLint 9 deprecated and
//   ESLint 10 removed entirely.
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
import * as tsParser from "eslint-parser-oxc";
import reactPlugin from "eslint-plugin-react";
import reactHooksPlugin from "eslint-plugin-react-hooks";
import jsxA11yPlugin from "eslint-plugin-jsx-a11y";
import importXPlugin from "eslint-plugin-import-x";
import prettierPlugin from "eslint-plugin-prettier";
import prettierConfig from "eslint-config-prettier";
import queryPlugin from "oxlint-plugin-query";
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
  { rules: importXPlugin.flatConfigs.typescript.rules },

  // `eslint-plugin-i18next` is still eslintrc-only — pull it in via compat.
  ...compat.extends("plugin:i18next/recommended"),

  // Project-wide settings + React/TS/etc. rules for source files.
  {
    files: ["**/*.{ts,tsx,js,jsx,mjs,cjs}"],
    // Tooling outside src keeps warning-only suppression cleanup. Source has
    // completed that migration and rejects unused directives in the override below.
    linterOptions: {
      reportUnusedDisableDirectives: "warn",
    },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      parser: tsParser,
      globals: {
        ...globals.browser,
        ...globals.node,
        ...globals.es2024,
      },
    },
    plugins: {
      react: reactPlugin,
      "react-hooks": reactHooksPlugin,
      "jsx-a11y": jsxA11yPlugin,
      query: queryPlugin,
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
      "import-x/extensions": [
        ".ts",
        ".tsx",
        ".cts",
        ".mts",
        ".js",
        ".jsx",
        ".cjs",
        ".mjs",
      ],
      "import-x/external-module-folders": [
        "node_modules",
        "node_modules/@types",
      ],
      "import-x/parsers": {
        "eslint-parser-oxc": [".ts", ".tsx", ".cts", ".mts"],
      },
      "import-x/resolver": {
        typescript: true,
      },
    },
    rules: {
      // Recommended rule packs we want everywhere.
      ...reactPlugin.configs.recommended.rules,
      ...reactPlugin.configs["jsx-runtime"].rules,
      ...reactHooksPlugin.configs.recommended.rules,
      ...jsxA11yPlugin.configs.recommended.rules,
      ...queryPlugin.configs.recommended.rules,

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
              "agentUpdatedSuffix",
              "isTabActive",
              "CanvasExtensionsUnsupportedError",
            ],
          },
          "object-properties": {
            exclude: ["[A-Z_-]+", "className", "aria-haspopup"],
          },
        },
      ],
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

      // Oxlint owns TypeScript-specific rules, including unused variables.
      "no-unused-vars": "off",
      "no-undef": "off",
      "no-redeclare": "off",
      "no-dupe-class-members": "off",
      "no-unreachable": "off",
      "no-const-assign": "off",
      "no-dupe-args": "off",
      "no-func-assign": "off",
      "no-import-assign": "off",
      "no-new-native-nonconstructor": "off",
      "no-obj-calls": "off",
      "no-setter-return": "off",
      "no-this-before-super": "off",
      "constructor-super": "off",
      "getter-return": "off",
      "no-class-assign": "off",
      "no-dupe-keys": "off",
      "no-new-symbol": "off",
      "no-unsafe-negation": "off",
      "no-with": "off",
      "no-var": "error",
      "prefer-const": "error",
      "prefer-rest-params": "error",
      "prefer-spread": "error",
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

  {
    files: ["src/**/*.{ts,tsx}"],
    linterOptions: { reportUnusedDisableDirectives: "error" },
  },

  // @shadcn/lint — design-system linter for Tailwind v4.
  // Rules: https://github.com/shadcn-ui/lint/blob/main/docs/rules.md
  // Arbitrary values fail by default; only the exact audited owners
  // below stay warning-only until their color/layout audit is complete.
  // Class existence does not need component contracts. With no remaining
  // unknown utilities, new findings fail lint; appearance contracts remain opt-in.
  // Canvas primitives use #/ui, not the plugin's default components/ui path.
  // require-static-classes is enabled for those consumers; imported class
  // constants remain opaque, so its documented narrow exceptions remain.
  // The raw Tailwind palette and undeclared named color utilities now fail globally.
  // The former owner-local legacy color aliases have been retired.
  // no-restyle first protects divider/toggle appearances; layout remains public,
  // and ToggleSwitch callers can dim the control for disabled/pending states.
  // Carets expose layout and text color; their padding/shape stay internal.
  // Stateful carets own rotation through isOpen; generic icons retain orientation.
  // Audited owners additionally scan literal class maps. Define contracts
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
      "shadcn/no-arbitrary-values": "error",
      "shadcn/no-restyle": [
        "error",
        {
          // Adopt only primitives whose appearance contract is already settled.
          componentImports: [
            "^#/ui/(divider|toggle-switch|combobox-caret|context-menu|help-link|pre|typography)$",
            "^#/ui/dropdown/dropdown$",
            // Match the existing re-export path explicitly too.
            "^#/components/features/automations/toggle-switch$",
          ],
          allow: ["layout"],
          contracts: [
            // Body/generic typography own metrics. Callers keep text flow and
            // interaction motion (settings navigation's hover/reduced-motion).
            // Deny fixed menu-size utilities explicitly rather than depending
            // on the locked plugin's custom utility/font-size classification.
            // Attached exports are flattened by the locked plugin (TypographyText).
            {
              pattern:
                "^(Typography(Text|Paragraph|CodeBlock)?|Text|Paragraph|CodeBlock)$",
              allow: [
                "layout",
                "text-color",
                "text-alignment",
                "text-wrap",
                "text-overflow",
                "line-clamp",
                "motion",
                "p",
                "px",
                "py",
                "ps",
                "pe",
                "pt",
                "pr",
                "pb",
                "pl",
              ],
              deny: ["menu-caption-text", "menu-detail-text"],
              message:
                "Use Typography variants for size, weight, family, leading, tracking and case; caller classes control layout, text flow, colors and motion.",
            },
            {
              pattern: "^(Typography)?H[123]$",
              allow: [
                "layout",
                "text-color",
                "text-alignment",
                "p",
                "px",
                "py",
                "ps",
                "pe",
                "pt",
                "pr",
                "pb",
                "pl",
              ],
              message:
                "Use heading variants for font size and leading; caller classes control layout, title padding and text color.",
            },
            {
              pattern: "^Dropdown$",
              allow: ["layout", "text-color"],
              message:
                "Use Dropdown variants for trigger appearance; caller classes control dimensions, placement and text color.",
            },
            {
              pattern: "^Pre$",
              allow: ["layout", "border-w", "border-color"],
              message:
                "Use Pre variants for typography, surface, padding, radius and shadow; caller classes control layout and border framing.",
            },
            {
              pattern: "^ContextMenu$",
              allow: ["layout", "gap-*"],
              message:
                "Use ContextMenu variants for its surface, shape, padding and text; caller classes control placement, scrolling and row gaps.",
            },
            {
              pattern: "^HelpLink$",
              allow: ["layout", "text-color"],
              message:
                "Use HelpLink size for typography; keep caller classes to layout and text color, including suffix text.",
            },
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
      "shadcn/no-raw-colors": "error",
      // Inline appearance fails by default. Exact measured-owner debt stays
      // warning-only below; CSS variables need no broad property/color exemption.
      "shadcn/no-inline-styles": "error",
      "shadcn/require-static-classes": [
        "error",
        { componentImports: ["^#/ui(/|$)"] },
      ],
      "shadcn/no-unknown-classes": "error",
    },
  },
  {
    // Canvas App views create real DOM nodes rather than JSX class attributes.
    files: ["src/extensions/canvas-extension-app-view.ts"],
    rules: {
      "shadcn/no-arbitrary-values": ["error", { scanAllStrings: true }],
      "shadcn/no-raw-colors": ["error", { scanAllStrings: true }],
    },
  },
  {
    // Exported recipes can be opaque at their consumers; check their colors here.
    // This naming convention is reserved for shared class recipes, not program tags.
    files: ["src/utils/*-classes.ts"],
    rules: {
      "shadcn/no-raw-colors": ["error", { scanAllStrings: true }],
    },
  },
  {
    // A selector target for this row's :has() relationship, not a CSS utility.
    files: [
      "src/components/features/conversation/conversation-overview-diffs-row.tsx",
    ],
    rules: {
      "shadcn/no-unknown-classes": [
        "error",
        { allow: ["conversation-overview-diffs-git-action"] },
      ],
    },
  },
  {
    // Exact audited backlog; new owners (including siblings) use the error default.
    // Remove an owner after migrating its remaining color/geometry values.
    files: [
      "src/components/features/conversation-panel/cloud-new-conversation-menu.tsx",
    ],
    rules: { "shadcn/no-arbitrary-values": "warn" },
  },
  {
    // Check reusable recipes before consumers hide them behind imported constants.
    files: ["src/utils/*-classes.ts"],
    rules: {
      "shadcn/no-arbitrary-values": ["error", { scanAllStrings: true }],
    },
  },
  {
    // Additionally audit literal class recipes that dynamic map/helper lookups hide.
    // Keep broad string scanning away from unrelated program tags.
    files: [
      "src/components/features/backends/backend-status-dot.tsx",
      "src/components/features/markdown/blockquote.tsx",
      "src/components/features/mcp-page/mcp-server-health.tsx",
      "src/components/features/chat/tool-visualizers/primitives/diff-view.tsx",
    ],
    rules: {
      "shadcn/no-raw-colors": ["error", { scanAllStrings: true }],
    },
  },
  {
    // These exact owners hide class recipes behind maps or helper returns.
    // Siblings and program-data modules retain ordinary class-context scanning.
    files: [
      "src/components/features/automations/setup/setup-field.tsx",
      "src/components/features/backends/managed-agents/managed-agents-labels.ts",
      "src/components/features/home/featured-automations/automation-run-activity-metrics.ts",
      "src/components/features/chat/chat-messages-skeleton.tsx",
    ],
    rules: {
      "shadcn/no-arbitrary-values": ["error", { scanAllStrings: true }],
      "shadcn/no-raw-colors": ["error", { scanAllStrings: true }],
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
    // Exact audited backlog; runtime geometry still needs its owning migration.
    // The embedding API and syntax palette retain their separate boundaries below.
    files: [
      "src/components/features/conversation-panel/cloud-new-conversation-menu.tsx",
      "src/components/features/setup-guide/super-admin-setup-guide.tsx",
    ],
    rules: { "shadcn/no-inline-styles": "warn" },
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
