## Native folder drag image

The folder drag preview stays a direct child of body and is not itself a Canvas
root: it receives only the exact `data-agent-server-ui-drag-image` marker. The
standalone app already marks body as a Canvas root, so its existing root styles
still apply to the clone and descendants. An unmarked embedding host's body leaves
the clone outside the embedded roots; the drag marker must not activate root
defaults or descendant utilities there. Strict selector equality preserves only
the dedicated marker rule without a root prefix; descendant, pseudo and similarly
named selectors retain normal scoping. Do not copy source-root theme values:
`--oh-surface-raised` retains its existing body-level evaluation. The measured
pixel width travels through
`--folder-drag-image-width`; the stylesheet sets only named shell custom-property
defaults. The native renderer binds its original inline properties to these values
with `var()` references, preserving inline cascade against host rules. This explicit
native-renderer bridge is not a claim that generic DOM style writes are linted.
Keep the shadow alpha in its separate named CSS custom property: minification
otherwise quantizes even an opaque rgba() value to 8-bit hex. Browser resolution
of that alpha token retains the exact 0.35 value. Do not replace inline bindings with normal CSS declarations:
that changes precedence against host selectors. Preserve grab offsets, cloned
content and delayed removal.

## Composer input typography

ChatInputField and onboarding SayHelloStep share `text-composer`, an exact 16px
font role independent of the host root font size. Register it in `cn` as a font
size so colors and later font-size/leading overrides retain normal precedence.
The chat wrapper keeps `leading-0`; the editable field keeps `leading-5`.
The existing unlayered `.chat-input` recipe owns inherited text overflow and
`white-space: pre-wrap`; the shorthand wins over utility-layer wrap/collapse
inheritance. Keep multiline editing, focus, disabled state and onboarding
submission behavior unchanged. Both owners reject new arbitrary values.

## Arbitrary-value default and remaining backlog


The managed-session sidebar header shares `sidebar-section-bleed-width` for its existing `calc(100% + 0.625rem)` width. `managed-agent-menu-height` preserves the chooser list’s `40vh` max-height and overflow scrolling. Keep switching agents, session launch, keyboard dismissal and focus behavior unchanged. This owner rejects arbitrary classes.

`shadcn/no-arbitrary-values` rejects arbitrary classes throughout `src`, including
new files, routes, helpers and primitive implementations. Named scale values,
semantic tokens and the existing legitimate recipes remain valid.

Only the exact audited legacy paths in `eslint.config.js` retain warning
severity while their remaining styles are audited. New siblings and owners
receive the error default.
Remove a warning override after migrating that owner's remaining values. Keep
measured geometry and theme colors with their owners rather than adding broad
property allowances or moving literals merely to silence a warning. Executable
probes cover the error default, every warning boundary and existing recipes in
`__tests__/scripts/arbitrary-values-lint.test.ts`.

## Reaction picker position

The reaction picker uses `left-(--picker-shift)` for its measured horizontal
shift when it opens above a message. Keep the viewport clamp, beside/above
placement, reaction submission, keyboard dismissal and focus return unchanged.
This owner uses the existing arbitrary-value error default without a suppression.

## Run-log tab variable

Run-log tabs use the supported parenthesized CSS-variable utility for the existing
host variable --oh-primary. Keep that variable distinct from --oh-color-primary;
the migration preserves both host overrides and the currentColor fallback when
it is unset. The owner now rejects new arbitrary classes at error severity.
Keep tab selection, keyboard behavior and log output unchanged.

## Shared class-recipe values

Arbitrary-value checks also scan literal recipes in `src/utils/*-classes.ts`,
including new modules following that convention. Named classes and supported
state/container selector variants remain valid. Every shared recipe module now
receives this scan, including extension-module-card-classes and
settings-like-page-layout-classes. `dark:bg-extension-module-pill-overlay`
preserves the dark-only four-percent white pill background; caller background
colors keep their normal cn precedence. `settings-page-scroll-gutter` reserves
stable gutters for all three settings/aside-free scroll shells. Keep program
tags outside this recipe-module convention.

## MCP catalog paint and masks

McpLogoBadge passes catalog-provided background, optional ink and white-mark mask URLs through local CSS custom properties. mcp-logo-mask retains contain/no-repeat/center. Keep bundled Slack SVGs, brand images, theme-aware white-mark masking, the tertiary fallback and image-error handling unchanged. Catalog background/ink still take precedence over normal caller color utilities; caller layout and important utilities keep their normal behavior. This owner rejects inline style properties; catalog data remains runtime-owned, not a palette approximation.

## MCP logo image inset

`mcp-logo-image-inset` preserves the remote image's `22%` padding at every badge
size. Keep bundled SVGs, tinted masks, catalog colors and missing-logo behavior
with their existing branches. The badge rejects new arbitrary values; dynamic
inline-style policy remains unchanged.

## Retired exit warning modal

ConversationPanel no longer carries the legacy false-only exit-warning state
or its unreachable modal. Keep reachable new-thread, close, stop, delete and
archive actions with their existing owners. The retired path has no legacy
arbitrary-value warning exemption; a reintroduced owner follows the error
default.

## Owner-scoped selector hook

The non-utility `conversation-overview-diffs-git-action` selector marker is
allowed only in conversation-overview-diffs-row, whose :has() relationship
consumes it. New siblings and other source owners reject it as an unknown class.
The environment-switch-overlay animation hook is recognized from project CSS
without a lint exemption. Do not add a global unknown-class allowance for an
owner-local selector target.

## Corrective nudge icon spacing

`corrective-nudge-icon-offset` preserves the SDK informational note icon
margin at exactly 5px, independent of root font size and spacing overrides.
Keep its role, text, 14px icon size and muted note presentation unchanged.
The owner now rejects arbitrary classes. Real UI verification needs a genuine
SDK/provider empty-turn nudge; a synthetic user message does not establish it.

## Raw-color class-map scanning

`shadcn/no-raw-colors` rejects raw Tailwind palette utilities, undeclared named
color utilities and raw SVG paint throughout source, including primitive
implementations. The former device verification, Markdown quote, Bash, diff and
output-pane legacy alias allowances are retired. Device primary buttons inherit ink (the old
foreground alias emitted no CSS). Quotes retain fixed #8c8c8c ink through the
markdown-quote role; tool-failure/tool-success and their surface roles preserve
fixed result ink and ten-percent fills, independent of theme feedback colors.
`bg-background` is recognized natively, and unused `bg-content1` is no longer
exempt. Backend-status-dot, Markdown blockquote, DiffView ROW_STYLE and
mcp-server-health retain literal class-recipe scanning behind map/helper lookups;
keep broad scanning away from unrelated program tags. Executable probes use the
real flat config in `__tests__/scripts/raw-colors-lint.test.ts`.

Bracketed hex/rgba color classes remain covered by the independently staged
`shadcn/no-arbitrary-values` policy above. Do not claim that the palette guard
finishes that migration or checks opaque runtime expressions.

## Shared class-recipe colors

Shared `src/utils/*-classes.ts` modules are class definitions, so raw-color
checks scan their literal recipes at the definition. New modules following this
convention receive the same guard. Use declared semantic tokens; palette and
undeclared color utilities fail even when consumers import an opaque constant.
Unrelated program-tag modules stay outside broad string scanning. This color
guard does not replace the separately staged arbitrary-value policy.

## Sidebar geometry

`mobile-sidebar-width` retains the smaller of 300px and 85vw. The conversation
header and backend footer share `sidebar-section-bleed-width` for their existing
100% + 0.625rem width; keep their negative margin and padding with each owner.
The collapsed backend popover keeps its -4px bottom offset. These three sidebar
owners reject new arbitrary values; measured inline-style policy is unchanged.

## Horizontal scroll fades

`from-scroll-fade` resolves the existing `--oh-scroll-fade-from` ancestor override with `--oh-color-base` as fallback. The `scroll-fade-surface` utility sets that override to `--oh-surface` for Markdown artifact cards. Keep left/right edge visibility, direction, animation and scroll handling with their current owners; do not replace this override with a fixed palette color.

## Inset-shadow recipes

`shadow-badge-inset` retains the existing 1px inset highlight and 18% mix of
`--oh-contrast`, including Tailwind's supports/fallback behavior. Reorder-before
and reorder-after retain +2px/-2px inset edges in `--oh-focus`. These stay normal
shadow utilities; register them in cn's shadow group so caller shadow geometry
and shadow colors remain independent. Keep drag state and ordering with the
existing pinned-card owner; do not replace fixed pixels or public color hooks.

## Inline-style default and remaining backlog

`shadcn/no-inline-styles` rejects inline appearance throughout `src`, including
new files, routes and primitive implementations. Numeric CSS custom properties
and semantic token references pass; hardcoded variable colors, opaque styles
and style elements fail. Keep measured values in owner-local custom properties;
classes or scoped CSS own the declarations that consume them.

Only two exact owners retain warnings: cloud-new-conversation-menu and
super-admin-setup-guide. The authoritative paths are in `eslint.config.js`; new
siblings are errors. Remove an override after its measured styles are migrated.
`__tests__/scripts/inline-styles-lint.test.ts` exercises these boundaries.

The public embedding root retains its caller-owned `style` / `styleOverrides`
API exception. The separate syntax-theme adapter permits only its audited
`syntaxTheme` palette identifier and still rejects literal inline appearance.
Do not broaden either exception or replace renderer-owned objects with static
classes. These lint boundaries do not change runtime rendering or backend APIs.

## Budget meter width

The budget meter passes its existing capped usage percentage through
`--budget-progress-width`; a width utility consumes it on the fill itself.
Keep actual spend text uncapped, the width cap at 100%, and the error color
threshold strictly above 80%. Missing/unpriced costs and nonpositive caps
retain the BudgetDisplay empty state. This owner rejects direct inline
appearance; no budget API or limit behavior changes.

## Virtual message geometry

Virtualized messages reject inline styling. Tailwind classes own relative/absolute
position, full width and the shell's non-shrinking flex behavior. Owner-local
custom properties carry the measured total height in pixels and the unchanged
translateY(start - scrollMargin) transform. Preserve the existing scroll anchoring,
measurement seeds, thresholds, row identity and read-only/plain-list behavior.

## Inline LLM editor

`agent-inline-llm-editor-height` keeps the editor's `70vh` max-height and
existing vertical scrolling.
`chat-input-llm-profile-picker.tsx` and `agent-profiles-local-view.tsx` reject
new arbitrary values. Preserve the original viewport/rem units and profile
selection behavior when changing these owners.

## Settings list height

`settings-list-height` retains the scrollable list's `min(70vh, 39rem)`
cap. Keep scrolling and sticky headers on their current elements. The shared
settings list helper rejects new arbitrary values.

## Tag and skill overflow placement

`ConversationTagChips` and `SkillCardPillRow` use fixed-position utilities
bound to `--overflow-popover-top` / `--overflow-popover-left`. Their existing
measurement and viewport-clamping calculations supply pixel values; classes
own positioning and appearance. Keep resize/scroll updates, Escape/outside
click dismissal, and isolation from card activation with each popover.
Both owner files reject inline appearance properties; dynamic measurements
remain CSS custom properties.

## Skill Loading

Public skills are loaded from the `@openhands/extensions` npm package at build time through `SKILLS_CATALOG` from `@openhands/extensions/skills`. `SkillsService` maps catalog entries to `SkillInfo` and merges them with user and project skills fetched from the Agent Server using `load_public: false`.

Bundled catalog skills use the persisted `enabled_skills` allow-list defaulted from `DEFAULT_ENABLED_SKILL_NAMES`. User and project skills remain enabled unless listed in `disabled_skills`. Keep this logic centralized in `src/utils/skill-enablement.ts`. The Agent Server no longer clones the extensions repository or uses `EXTENSIONS_REF` for public skills.

## Model picker scrolling

The shared settings dropdown and provider/model selectors apply the same
18rem list cap, vertical scrolling and overscroll containment through classes.
The selected free-model badge keeps its measured left offset in a local CSS
property. These owners and `chat-input-llm-profile-picker.tsx` reject inline
style properties while allowing numeric custom properties. Keep wheel
propagation, search, selection, resize listeners and portal ownership unchanged.

## Composer menu anchors and bounds

Composer overflow retains fixed placement at z-index 9999, its measured top/left coordinates, 8px gap and transform: translateY(-100%) through composer-overflow-anchor. Keep fit calculations, portal ownership, focus and submenu actions unchanged. The model lists reuse dialog-scroll-height (60vh); submenus reuse tools-submenu-offset (-4px). Both composer menu owners reject arbitrary classes and inline style properties while allowing measured CSS custom properties.

## Resizable conversation panel styles

`ConversationMain` passes its existing desktop resize percentages through
`--conversation-chat-width` and `--conversation-tools-width`. Keep transition
states in classes: the container uses all/none; Chat uses width/none; Tools
uses all or `transition-panel-reveal` (`opacity, transform`) while dragging.
The width variables and desktop width classes are absent on mobile.

Preserve Tools close/reopen, the automation setup's hidden-agent zero/full
width branches, and drag/secondary-drawer transition suppression. This owner
rejects inline appearance properties; measured widths remain runtime data.

## Text shimmer motion

`text-shimmer!` owns the repeating clipped gradient and one shared `oh-text-shimmer` keyframe in the scoped stylesheet. The 200%-wide background travels 16% for each 8% period; per-instance CSS properties retain duration and spread. Its important appearance declarations preserve the previous generated inline values taking precedence over caller styles; unrelated caller layout styles and semantic attributes still pass through. Reduced motion keeps the existing static muted branch. This owner rejects inline appearance properties.

## Shared motion recipes

`src/utils/form-control-classes.ts` uses named shell and transform recipes.
Keep each transition's property list, timing fallback, duration fallback and
important modifier intact; `transition-transform` includes more properties than
the existing transform-only contract. Register custom transition and animation
names in `cn` so later caller utilities retain Tailwind's conflict precedence.

## Conversation menu anchors and preview

Local New conversation, Git actions, conversation name, Overview options,
tabs options and Overview peek bind measured pixel coordinates through
`--new-conversation-menu-*`, `--git-actions-*`, `--name-menu-*`,
`--overview-menu-*`, `--tabs-menu-*` and `--overview-peek-*` respectively.
Classes own fixed positioning, stacking and coordinate/width bindings.
Preserve the existing anchor offsets, viewport clamping, upward flip,
resize/scroll listeners, focus/dismissal and non-portaled fallback. Flipped
menus clear the unused top/bottom variable. Overview peek keeps its shared
panel-width constant.

`conversation-share-toggle-on` retains `calc(1rem - 1px)` translation;
`conversation-name-mobile-offset` retains 34% translation on the inline mobile
fallback only. All six owners reject both inline appearance properties and arbitrary class
values. Menu actions and their
agent prompts stay unchanged.

## Measured automation menu anchors

Dashboard add/view menus and kebabs retain fixed placement at z-index 9999; the Home menu retains z-index 100000. Keep existing gaps, measured-height bottom flipping, viewport gutter, resize/scroll updates and focus handling with their owners. CSS custom properties carry only measured pixel coordinates; omit the unused top/bottom variable when flipping so its CSS inset computes to auto. These four menu owners reject inline style properties.

## Automation activity bar geometry

`rounded-sparkline-bar` preserves a fixed 1px radius for activity bars and
their tooltip markers. Hover and focus-visible use the standard `scale-x-140`
and `scale-y-115` values, equivalent to 1.4 and 1.15. Keep the 100ms transform
transition, reduced-motion handling, hit targets, status colors and measured
bar heights unchanged. The sparkline owner rejects new arbitrary classes.

## Loading and activity recipes

Setup fields use `ring-automation-streaming/80` and `shadow-automation-streaming`
for the existing #D5C76B ring and 24px/24% glow. `ring-offset-base` emitted no
CSS and is removed without introducing offset paint; keep `ring-offset-2`.
Managed session ready dots retain their 3px halo, 22% srgb mix of
`--oh-status-success`, and Tailwind supports fallback through
`shadow-session-ready`. `bg-automation-pending` keeps the exact -45deg hatch,
1.5px/3px stops, and `--oh-muted`/`--oh-border` hooks.

The chat loading pattern keeps nine ordered percentage widths through
`w-chat-skeleton-*`; do not approximate them with root-scaled geometry.
Keep the existing heights, alignment, animation and helper/consumer logic.
These four exact definition owners scan all literal strings for arbitrary
values and raw colors; sibling program-data modules do not. Register shadow,
background-image and width recipes in `cn` so caller precedence remains normal.
Rendered consumer CSS and scoped library output have executable contracts.

## Exact rem layout aliases

Automation popover widths, run-phase limits and conversation hover-action reserves use the existing spacing scale (`min-w-40`, `min-w-64`, `max-w-112`, `max-w-48`, `min-w-15`) instead of equivalent arbitrary rem literals. Preserve each responsive hover/focus variant. Geometry is equivalent on the default spacing scale; explicit host scale overrides follow normal named-token behavior. Do not apply this substitution to fixed pixel geometry: a rem alias would change behavior when the embedding root font size differs.

## Measured settings menu anchors

Agent, LLM, provider-connection and model-router menus retain their 8px gap, fixed positioning, z-index 9999 and max-content portal width. Keep top/right measurements and resize/scroll listeners with each owner; only numeric pixel coordinates cross into CSS custom properties. Unanchored rendering and keyboard/focus behavior remain unchanged. These four menu owners reject inline style properties.

## Settings control recipes

Settings beta badges use the standard `font-medium` weight (500).
`meta-profile-menu-width` retains the actions menu's fixed 160px width,
including when an embedding root uses a different font size. Keep menu
positioning, focus navigation and the controlled checkbox state with their
existing owners. Both owners reject new arbitrary values.

## Backend manager height

`backend-manager-height` preserves the backend list's 70vh maximum.
`managed-agents-dialog-height` preserves the managed view's 80vh height; it is
a height, not a maximum. Keep the two view branches and their scroll owners
unchanged. The modal rejects new arbitrary classes; measured inline styles
elsewhere retain their existing policy.

## Settings credential colors

ACP settings retain the existing fixed dark overrides through
`acp-settings-muted` (#717888) and `acp-settings-divider` (#3d4046).
Do not substitute the theme-dependent cool-grey palette for these colors.
Broken-provider profile badges use `text-on-warning`, resolving the existing
`--oh-warning-foreground` hook, and retain their dark `text-black` override.
The three settings appearance owners reject new arbitrary values.

## Canvas version feedback

The update card, version tile, and version dialog share named dark update
colors. Preserve their light status roles, the version copy's existing
`--oh-text` override, and the update dialog's `dialog-content-height` cap.
All three owners reject new arbitrary values.

## High-risk alert colors

`dark:border-high-risk-border` (#FF0006) and `dark:bg-high-risk-surface`
(#4A0709) retain the high-risk alert's exact dark colors independently of
theme palette overrides. Keep dark white text, light danger/contrast roles,
high-only severity gating and caller color precedence unchanged. The shared
risk-alert owner rejects new arbitrary values. Its rendered-class compiled
CSS contract lives in `__tests__/themes/shared-recipes.test.ts`.

## Git control borders

The repository button, unlinked branch chip, and Workspace mode button use
`dark:border-git-control` for their shared 50% dark border. These owners reject
new arbitrary values. Preserve their light borders, hover states, and the
separate styling for linked Git controls.

## Commit viewer geometry

The commit and Uncommitted rows reserve the same `7ch` monospace column through
`w-commit-sha`. The Monaco wrapper applies its measured pixel height through
`h-(--editor-height)`. Keep these three components free of arbitrary values.

## Operator feature policy

An operator can turn Canvas features off at startup (`AGENT_CANVAS_FEATURES` /
`AGENT_CANVAS_FEATURES_FILE`; see `docs/SELF_HOSTING.md`). Gate a feature
through one API:

```ts
const featurePolicy = useFeaturePolicy();
if (!featurePolicy.isEnabled("backends.add")) …
```

- Write the feature ID as a string literal at the call site, including
  `feature: "<id>"` fields on nav or menu items. IDs are typed by `FeatureId`
  (a Rule 3 union below), so `grep -rn '"backends.add"' src` lists every gate.
- Gate the control where the UI decides whether to render it. Cover keyboard
  access through the same control and preserve the actions needed for setup
  and recovery.
- Embedded Canvas inherits the enclosing `FeaturePolicyProvider` when the host
  omits `featurePolicy` on `AgentServerUIProviders`. An explicit prop replaces
  that scope. Standalone Canvas reads the startup policy.
- Rules grow one at a time. A new ID, or an existing ID covering one more
  element, is its own PR or commit: add a test for each element, and update the
  ID's description in `config/features.json` so it lists exactly what the ID
  hides.
- Adding an ID: add it to `config/features.json` (the launcher validates against
  it) and to `FEATURE_IDS` in `src/feature-policy/feature-policy.ts`; a contract
  test keeps the two equal.
- Say "feature policy", not "feature flag": Cloud's server-sent
  `WebClientFeatureFlags` is a different thing.

## Planning surface colors

Planning borders and the mode switch share `planning-accent` (#597ff4).
The mode switch fill and plan-preview link share `planning-accent-surface`
(#4a67bd). These exact legacy colors are independent of theme palette overrides.
Keep disabled, hover, planning-mode and execution-mode branches unchanged.
The four planning appearance owners reject new arbitrary values.

## Project coordinator foreground

The project page's coordinator button uses `text-on-accent`, whose theme alias
resolves to the existing `--oh-accent-foreground` value. Keep its primary
background, hover opacity, route and visibility condition unchanged. The
project route rejects new arbitrary classes; no color palette is changed.

## Project sidebar menu placement

Project menus and the collapsed Projects popover keep measured pixel coordinates in local `--project-menu-*` properties. Fixed placement and z-index 100000 belong to their classes. Preserve the existing 8px viewport gutter, 140px upward-flip estimate, ellipsis/right-click anchors, Escape/outside dismissal and project actions. Unused left/right coordinates stay absent so the corresponding inset remains auto. `project-sidebar-height` keeps the expanded list at 40vh. This owner rejects inline appearance and arbitrary values.

## Workspace files

The open-file strip hides the scrollbar through `file-strip-scrollbar-hidden`
while retaining horizontal scrolling. File discovery uses
`file-discovery-viewport-height` for its 90vh cap and keeps its vertical
overflow on the dialog body. Both owners reject new arbitrary values.

Local Files discovery preferences belong to `misc_settings.app_preferences.workspace_file_discovery`, keyed by working directory on the active backend. `useWorkspaceFileDiscovery` reads the settings cache and saves sparse workspace patches. Preserve default exclusions and the 2,000-file cap when no configuration exists. Fetch one extra result to distinguish truncation from an exact-size list. Cloud keeps its server-side listing contract without these controls.

## Conversation reading bounds

`btw-messages-height` retains 40vh and `overview-mobile-content-height`
retains min(50vh, 420px). The large Pre variant reuses `dialog-scroll-height`
(60vh), while message-only launch confirmations reuse `dialog-content-height`
(80vh). Keep scrolling, expansion, dismissals and measured desktop drawer width
with their current owners. Register the Pre max-height recipe in `cn` so a
caller's later max-height still overrides it. These four owners reject new
arbitrary classes; dynamic inline-style policy is unchanged.

## Workspace navigation geometry

Project sidebar headers reuse `sidebar-section-bleed-width` for the same
100% + 0.625rem extension as conversation headers. Keep the project header's
negative margin and padding intact. `conversation-status-dot-inset` retains
the header status icon's fixed 3.5px margin. Both owners reject new arbitrary
classes; menu positioning and status behavior remain with their current owners.

## Caret appearance contracts

`shadcn/no-restyle` recognizes direct, aliased, and namespaced imports from
`#/ui/combobox-caret`. Caret callers retain layout, icon sizing, and text-color
utilities; padding, background, shape, and effects belong to the primitive.
Use `isOpen` for rotation on `ComboboxCaretButton` and `ComboboxCaretInline`.
`ComboboxCaretIcon` is the generic SVG and still permits caller orientation.
Primitive implementations remain exempt from no-restyle. The existing narrow
static-class exceptions do not imply that opaque values are checked by no-restyle.

## Markdown code spacing

Inline code and workspace-path chips share `px-code-inline-x` / `py-code-inline-y`; plain code blocks use `p-code-block`. Their theme spacing entries retain em units so padding follows the element font. Register these spacing names in `cn()` so general and directional caller overrides keep normal precedence. The scoped library CSS and class-composition tests cover this contract.

## Syntax renderer palette boundary

`ThemedSyntaxHighlighter` owns selecting the registered Canvas Prism palette and passing it to react-syntax-highlighter. That library's `style` prop is a selector-to-declarations theme, not a DOM style object. Only the adapter permits its audited `syntaxTheme` identifier; literal inline properties and raw colors still fail there. Markdown, tool-result code and highlighted workspace source reject inline appearance and share the adapter. Keep their library-owned `customStyle`, code-tag and line-number settings, copy/expansion behavior and grammar registration unchanged.

## Message wrapping recipes

`message-word-break` retains `word-break: break-word` for chat bodies, corrective
nudges and toast content. Toasts also use Tailwind's `wrap-anywhere` for their
independent overflow-wrap behavior. Do not replace the former with `break-words`: it
sets a different CSS property. Toast-library container styles remain library-owned.

## Custom MCP editor bounds

The custom server editor reuses `dialog-viewport-width` for its 90vw width cap
and uses `mcp-editor-viewport-height` for its 90vh height cap. Keep its 32.5rem
preferred width, scrolling, pending-request dismissal guard and nested dialogs
with the editor. This owner rejects new arbitrary classes.

## File-drop illustration geometry

The file-drop illustration uses `file-drop-image` and `file-drop-arrow` utilities for fixed SVG pixel offsets and rotation. Preserve pixel units in embedded roots; the shipped scoped library CSS contract covers these coordinates.

## No Magic Strings

Avoid inline string literals when they represent reusable user-facing copy or shared program identifiers. The `i18next/no-literal-string` rule is set to `"error"` for configured JSX text and attributes, and targeted `no-restricted-syntax` rules enforce shared translation and query-key patterns. Do not claim broader lint enforcement than `eslint.config.js` provides.

### Rule 1 — User-facing strings go through i18n

Every visible string (button labels, headings, validation messages, `aria-label`, `title`, `alt`, toast copy, placeholders) **must** be routed through `react-i18next`'s `t()` keyed by an `I18nKey` enum member. Keys are declared once in `src/i18n/translation.json` with values for all 15 supported languages (see `src/i18n/index.ts::AvailableLanguages`), and `npm run make-i18n` regenerates `src/i18n/declaration.ts` + `public/locales/<lang>/openhands.json`. Run `npm run check-translation-completeness` when translations change; it is also part of the staged-file checks.

```tsx
// CORRECT
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";

const { t } = useTranslation("openhands");
return (
  <button aria-label={t(I18nKey.CHAT$DISMISS_LABEL)}>
    {t(I18nKey.CHAT$DISMISS)}
  </button>
);

// WRONG -- ships English to every locale; flagged by i18next/no-literal-string
return <button aria-label="Dismiss">Dismiss</button>;
```

Key naming follows the existing `CATEGORY$IDENTIFIER` convention (see `src/i18n/translation.json` — common prefixes: `CHAT_INTERFACE$`, `SETTINGS$`, `COMMON$`, `BUTTON$`, `HOME$`, `MICROAGENT$`, etc.). Reuse an existing prefix; only introduce a new one when no sensible bucket exists.

The configured `jsx-attributes.include` list catches literal values for common user-facing attributes such as `aria-label`, `placeholder`, `title`, and `alt`. Continue to route user-facing strings through `t()` even when an uncommon prop is outside that list.

### Rule 2 — Non-UI identifiers live in named constants, not inline literals

For strings the user never sees but the program reads (storage keys, event names, query keys, route paths, env-var names, header names, hardcoded paths, feature-flag identifiers), declare a single named constant in the closest module that owns the concept and import it everywhere else. Co-locate related constants in a tiny dedicated file (`*-keys.ts`, `*-constants.ts`) when more than two callers need them.

```ts
// CORRECT
const ONBOARDING_COMPLETED_KEY = "openhands-onboarded";
localStorage.setItem(ONBOARDING_COMPLETED_KEY, "true");

// CORRECT -- query keys go through SETTINGS_QUERY_KEYS / SECRETS_QUERY_KEYS / …
//            in src/hooks/query/query-keys.ts (enforced by no-restricted-syntax)
queryClient.invalidateQueries({ queryKey: SETTINGS_QUERY_KEYS.all });

// WRONG -- duplicated literal across files, no compile-time link, silent typo risk
localStorage.setItem("openhands-onboarded", "true");
queryClient.invalidateQueries({ queryKey: ["settings"] });
```

Already-named constants in this repo include `DEFAULT_WORKING_DIR` (`src/api/agent-server-config.ts`), `OPENHANDS_I18N_NAMESPACE` (`src/i18n/index.ts`), `BUNDLED_BACKEND_ID` (backend registry), and the `*_QUERY_KEYS` helpers in `src/hooks/query/query-keys.ts`. Reuse these instead of re-inlining the literal.

### Rule 3 — Discriminated-union tags use string-literal types, not bare strings

When a string is part of a discriminated union or enum-like set (event kinds, backend kinds, tab IDs, agent statuses, observation result statuses), the type itself should constrain the literal. Pass values typed against that union, not raw `string`, so callers get autocomplete and the compiler catches typos.

```ts
// CORRECT
type BackendKind = "local" | "cloud";
if (backend.kind === "cloud") { … }

// WRONG -- `backend.kind` typed as `string`; "clould" compiles fine
if (backend.kind === "clould") { … }
```

### Allowed exceptions

- Test fixtures (`__tests__/`, `tests/e2e/`) may use inline literals for setup data — tests are the boundary where strings stop being magic.
- Non-localizable display glyphs (keyboard shortcuts like `⌘↩`, currency symbols, etc.) may stay inline behind an `eslint-disable-next-line i18next/no-literal-string` comment. Keep the disable on the single offending line; never widen it to a file-level disable for a single glyph.
- Generated files (`src/i18n/declaration.ts`, `public/locales/<lang>/openhands.json`) are produced by `npm run make-i18n`; do not hand-edit, do not lint-target.

When adding code that needs a new string, decide up front which rule it falls under: if a user reads it → Rule 1; if the program reads it → Rule 2; if it tags a union → Rule 3. Do not commit code that fails any of these rules just because the linter happens not to catch it.

- Vite dev mode can black-screen on first load with `504 Outdated Optimize Dep` if core client-entry deps are not prebundled; keep `react`, `react/jsx-runtime`, `react-dom/client`, and `react-router/dom` in `optimizeDeps.include`.
- Vercel deployment note: React Router builds for this repo must keep `build/client` intact on actual Vercel builds and include `presets: [vercelPreset()]` from `@vercel/react-router/vite`; flattening `build/client` during a Vercel build produces deployments with empty outputs (`routes: null`, no static files) and a production 404.

- The repo should include a root `LICENSE` file to satisfy the incubator-program requirements.
- OpenHands repo bootstrap files live under `.openhands/`:
  - `.openhands/setup.sh` installs `uv` (via `curl -LsSf https://astral.sh/uv/install.sh | sh`) if not present, installs frontend dependencies with `npm ci` when needed, creates `.env` from `.env.sample` if missing, appends `VITE_WORKING_DIR` for this repo when unset, and generates `src/i18n/declaration.ts` via `npm run make-i18n`.
- The repo now includes `.agents/skills/custom-codereview-guide.md`, adapted from `OpenHands/software-agent-sdk`, to force PR reviews to always leave either an APPROVE or COMMENT review instead of silently finishing with no review object.

- HeroUI rollback / migration notes:
  - The attempted HeroUI v3 upgrade changed global theme wiring and homepage design tokens enough that the repo currently prefers `@heroui/react@2.8.10` until a broader visual validation pass is done.
  - Keep the v2 Tailwind integration active via `@plugin '../hero.ts'` in `src/tailwind.css` and source HeroUI classes from `node_modules/@heroui/theme/dist/**/*`.
  - The settings UI currently relies on the v2 `Autocomplete` + `AutocompleteItem`/`AutocompleteSection` APIs in `settings-dropdown-input.tsx` and `model-selector.tsx`; a future v3 retry will need to replace those controls again.
- Library i18n is now namespace-scoped under `openhands`: `src/i18n/index.ts` exports `OPENHANDS_I18N_NAMESPACE`, `translationResources`, and `waitForI18n()`, `scripts/make-i18n-translations.cjs` emits `public/locales/<lang>/openhands.json`, standalone `src/entry.client.tsx` explicitly awaits i18n init, and host apps can register bundles via the `@openhands/agent-canvas/i18n` subpath export.

- Route decoupling note: `src/components/` should stay free of direct `react-router` imports. Route state now flows through `src/context/navigation-context.tsx`, the standalone app bridges router state with `src/routes/react-router-navigation-provider.tsx`, and link-like UI should use `src/components/shared/navigation-link.tsx`.
- Test helper note: `test-utils.tsx` now wraps renders with a default `NavigationProvider` (`currentPath: "/"`, `conversationId: "test-conversation-id"`). Navigation-sensitive tests can override that via `renderWithProviders(..., { navigation: { ... } })`.
- CSS isolation for embeddable/hosted use now relies on a scoped wrapper attribute: all bundled CSS is prefixed under `[data-agent-server-ui]` via `postcss-prefix-selector` in `vite.config.ts`, with selector exceptions handled by `transformAgentServerUISelector()` in `src/styles/agent-server-ui-style-scope.ts`. That transform must remap global selectors like `:root`, `html`, and `body` directly onto the scoped shell instead of emitting impossible descendants such as `[data-agent-server-ui] :root`.
- The library ships its CSS as `dist/styles.css`, exported as `@openhands/agent-canvas/styles.css`: `src/index.ts` imports the single entry `src/styles.css` (which `@import`s `index.css`, then `tailwind.css`), and `build.lib.cssFileName` names the extracted file. Keep it one CSS import: Vite's CJS output turns adjacent stripped CSS requires into a dangling comma. Hosts import it explicitly; the JS entries stay free of CSS imports. Do not add a `sideEffects` glob list to package.json: any list marks the unlisted JS side-effect free, and the library build then drops modules such as `dist/components/browser/index.js`. `__tests__/vite-config.test.ts` builds the library and checks that the stylesheet is scoped and `dist/index.cjs` parses; `__tests__/package-library.test.ts` checks the export.
- Public embedding entry points should use `AgentServerUIProviders` (scoped root on by default) or `AgentServerUIRoot` for manual control. The standalone app already renders its own scoped root in `src/root.tsx`, so `src/entry.client.tsx` must pass `withStyleRoot={false}` to avoid nesting duplicate shells. Keep `AgentServerUIRoot` and the scoping constants re-exported from `src/lib/index.ts` so library consumers can customize the host wrapper without reaching into private paths.
- `AgentServerUIRoot`'s themed inner wrapper must set a default `color: var(--foreground)` in addition to the `dark` / `data-theme` markers; otherwise inherited text and `currentColor` SVG icons fall back to dark browser defaults after CSS scoping, causing dark-on-dark regressions on pages like the home screen.
- Theme/customization tokens for the embedded shell are exposed as `--oh-*` CSS variables. Override them through `styleOverrides`, `style`, or host CSS targeting `[data-agent-server-ui]`; Tailwind theme tokens in `src/tailwind.css` should continue to reference those variables with `@theme inline` so host apps can restyle the UI without reworking component class names.
- Named control radii (`rounded-pill`, `rounded-composer`, `rounded-file-action`, `rounded-facet-control`) retain the existing absolute pixel values in `src/tailwind.css`. `cn()` registers these names in tailwind-merge's radius namespace so caller and directional overrides retain normal utility precedence. Keep the theme entries and merger registration aligned; do not replace these values with rem or percentage rounding.

- Catalog remove toggles and the model-invocation-off skill pill use the danger control palette in light themes and `feedback-error` ink with translucent role tints in dark themes. Use `catalog-remove-icon-stroke` for the remove marks. The toggle and skill pill builder reject new arbitrary values. Keep removal/restriction semantics red while following each theme; verify the actual rendered icon and small badge text against the catalog surface across all built-in themes.
- Small form feedback uses the `feedback-error` / `feedback-success` text roles (`--oh-feedback-error` / `--oh-feedback-success`), separately from the general danger/success control palette. Their built-in values must meet 4.5:1 on modal surfaces; host overrides remain owned by the embedding root. See `src/themes/README.md` and the theme contrast tests when migrating raw feedback colors.
- Regression coverage for the CSS isolation work lives in `__tests__/agent-server-ui-providers.test.tsx`, `__tests__/agent-server-ui-style-scope.test.ts`, and the browser-level CSS-isolation test in `tests/e2e/mock-llm/regressions/mock-llm-ui-regressions.spec.ts`.
- MCP credential selection: `SaveAsSecretToggle` keeps its native checkbox as the semantic control and uses `ToggleSwitchVisual` for the decorative track. Selection uses contrast/surface tokens. Keep both states' labels readable, allow long secret names to wrap with their help control, and preserve visible keyboard focus.

- Conversation history is loaded lazily, REST-first then WebSocket:
  - `useConversationHistory` (in `src/hooks/query/use-conversation-history.ts`) fetches only the most recent `INITIAL_HISTORY_PAGE_SIZE` (default 50) events using `sort_order='TIMESTAMP_DESC'`, then reverses to chronological order. Older pages are paginated in via `useLoadOlderEvents` when the user scrolls near the top of the chat.
  - `EventService.searchEvents(conversationId, conversationUrl, sessionApiKey, options)` returns the raw `EventSearchPage` (`{ items, next_page_id }`); options support `limit`, `pageId`, `sortOrder`, `timestampGte`, `timestampLt`. Both the local and cloud-proxy code paths forward the new params.
  - The main `ConversationWebSocketProvider` waits for the REST query to settle before opening its socket, then connects with `resend_mode='since'` and `after_timestamp=<latest preloaded event ts>` (falling back to `'all'` when the REST result is empty or errored). The legacy `resend_all=true` flag is removed for the main connection; the planning-agent sub-conversation still uses `resend_all` until it is migrated to the same REST-then-WS pattern.
  - The event store owns the main history continuation alongside its loaded conversation/scope. `addEvents(events, { nextPageId, hasMore, prepend? })` atomically merges a REST page and its pagination metadata. Initial metadata may refresh until older-page loading progresses; subsequent tail refetches and remounts preserve that continuation, and conversation/scope clears reset it. `useLoadOlderEvents` forwards the retained `pageId` without a timestamp filter; only cursorless history uses the legacy timestamp fallback. Bulk merges sort once, placing newly prepended rows before existing equal-timestamp rows in server page order while retaining existing row/streaming-slot order. Live/planner `addEvent` calls leave history pagination untouched and keep their existing append fast path and `eventIds` dedup.
  - `ChatInterface` wires `useLoadOlderEvents` into its scroll handler (threshold 80px from the top), shows a `data-testid="loading-older-events"` spinner during pagination, and preserves the visible scroll offset by storing the previous `scrollHeight` and adding the height delta after the older page renders.

  - `useLoadOlderEvents` intentionally distinguishes between "no anchor yet" (empty store before the initial REST seed, so `loadOlder()` should no-op) and "malformed oldest event" (store has an oldest event with no timestamp, so the hook throws, flips `hasMore` false, and `ChatInterface` surfaces the failure via the shared error banner instead of failing silently).

- Activity grouping in the chat stream:
  - `groupEvents` combines consecutive tools, successful/blocked hooks and reasoning; visible agent messages/thoughts, errors, approvals and artifact previews remain boundaries. `Messages` uses a one-step minimum so a completed group never unfolds just because the agent stopped. A lone blocked hook opens directly to its details; in mixed groups its blocked badge stays on the hook row, not the summary. Failed hooks remain standalone.
  - `useSessionActivityStore` owns observed initialization/resume steps and disclosure state, scoped by backend, organization and conversation. Launch/task aliases transfer the same entry to the real conversation. This is tab-local presentation history in sessionStorage, not an SDK event or cross-device transcript; old conversations do not gain invented initialization rows.
  - A READY sandbox leaves its session in `connecting` until the conversation socket is open and pending sends have settled. `ChatInterface` completes that handoff; startup/resume owns the progress row throughout. Pending user bubbles render before the active session group, keep failure/retry/stop controls, and omit their separate sending status only during that handoff. Later ordinary sends and connection recovery retain their own feedback.
  - Session entries and streamed/finalized message reasoning join the first following activity run. Session setup is excluded from tool counts. The live header shows activity; completion keeps the same group and summarizes actual tools, or the completed session when no tools ran.
  - Count summaries use natural English singulars and comma-separated sentence fragments. Later fragments use the i18n `continuation` context; casing is translated, never applied to tool names or paths. The separator is localized.
  - A one-tool group uses the existing descriptive tool title. It reveals the body directly only when there is no session entry, reasoning or other activity alongside it; mixed groups retain collapsed tool rows until the user opens them. Its shared step disclosure records revealed output so adding another tool or moving a failed ACP call outside the group preserves that output. Reasoning, session history, rejection/timeout indicators and actionable boundaries remain accessible.
  - Startup headers show the latest reported phase, independently of deduplicated history. Setup-only groups expose observed phase details directly; groups with tools retain a nested session entry. Phase labels describe observed activity, not inferred success or skipped steps. Other sandbox/composer status consumers keep their own labels.
  - Active startup/resume groups stay visible while the initial history page is unknown. Paginated history hides completed initialization until the beginning is loaded; resume entries use an observed event anchor when available and timestamp ordering otherwise. Errors and pending secret/confirmation forms stay outside collapsed details.
  - Coverage lives in `group-events.test.ts`, `event-group.test.tsx`, `messages-model-messages.test.tsx`, and `session-activity-store.test.ts` under `__tests__`.

- Home page workspace UX (local backend):
  - `FolderBrowserModal`'s "Use this folder" button adds **only the currently navigated directory** as a single workspace (named by its basename). It no longer iterates `subdirs` and adds each child as a separate workspace.
  - The `WorkspaceDropdown` sticky footer now exposes both "+ Add Workspace" (opens the folder browser) and "Manage Workspaces" (opens `ManageWorkspacesModal`, which lets users remove individual workspaces via `useWorkspacesStore.removeWorkspace`). The Manage button is hidden when there are no workspaces yet.
  - The conversation-panel new-thread picker (`ConversationPanelNewThreadPicker` in `src/components/features/conversation-panel/conversation-panel-new-thread-picker.tsx`, mounted from `conversation-panel.tsx`) is a `FolderPlus` icon button in the conversation-list header, not a labelled "+ New Conversation" button, and it branches on `backendKind`. Local backends get `LocalNewConversationMenu`, whose popover is a **flat list**, not the home-screen combobox: a leading "No workspace" entry plus one entry per stored workspace, each clicking through to `useCreateConversation` immediately (no separate Launch button). It mirrors the dropdown footer actions/pattern (`+ Add Workspace`, `Manage Workspaces`) locally rather than embedding `WorkspaceDropdown` itself. Cloud backends get `CloudNewConversationMenu` instead, a searchable repository picker (`useGitRepositories` / `useSearchRepositories`) with no workspace entries and no footer actions. The sidebar rail's "+ New Chat" item is a nav link to `/conversations` (`src/components/features/sidebar/sidebar-rail-body.tsx`), not this popover.
  - `useResolvedWorkspaces()` now returns `isLoading` / `isError` for parent-directory scans; `WorkspaceSelectionForm` should surface that state (status text and disabling the empty dropdown while parent results are still loading) instead of assuming the merged list is immediately ready.
  - `ManageWorkspacesModal` should require a confirmation step before removing either a saved workspace or a workspace parent; parent removals should mention the child-workspace impact, and tests should assert both the confirmation flow and that removing the selected workspace clears the launch selection.
  - In `useWorkspacesStore`, keep `clearWorkspaces()` scoped to literal workspaces only; use explicit helpers like `clearWorkspaceParents()` / `clearAll()` for broader resets so future callers do not accidentally wipe parent registrations.

- Default LLM model — `DEFAULT_SETTINGS.llm_model` (`"openhands/glm-5.2"`, defined in `src/services/settings.ts`) is the canonical frontend default. `buildConfiguredOpenHandsAgentSettings` in `src/api/agent-server-adapter.ts` **always** sends this value explicitly when the resolved `llm.model` is absent, empty, or whitespace-only — the frontend never relies on the agent-server SDK's own default (`gpt-5.5`). If you change the default model, update `DEFAULT_SETTINGS.llm_model` in `src/services/settings.ts`.

- Custom secrets are NOT auto-attached by the agent-server. `POST /api/conversations` only persists what the client sends in `request.secrets`; the persisted secrets store (`/api/settings/secrets`) is never read at conversation start. `buildStartConversationRequestWithEncryptedSettings` enumerates `SecretsService.getSecrets()` and turns each entry into a `LookupSecret` whose `url` points back at `/api/settings/secrets/{name}` and whose `headers` carry `X-Session-API-Key` for auth.

- MCP page layout: MCP is a **top-level** nav entry at `/mcp` (rendered by `src/routes/mcp.tsx`), shown right below "Skills" in `src/components/features/sidebar/sidebar.tsx`. `src/routes/mcp-settings.tsx` re-exports the new page so the published `MCPSettings` library symbol (in `src/components/settings/index.ts`) keeps the same shape. The legacy `/settings/mcp` redirect was removed in issue #1337. Marketplace catalog data and MCP logo mappings live in the MCP-capable entries from `@openhands/extensions/integrations`; the Slack API catalog option should point at `https://github.com/zencoderai/slack-mcp-server` and use `@zencoderai/slack-mcp-server`. Deprecated marketplace entries removed upstream (for example GitLab / Google Maps / Postgres / Puppeteer / SQLite) should disappear from the marketplace grid. The Installed section still needs to render and search arbitrary non-catalog custom servers via the raw server `name` / `command` fallback in `src/utils/mcp-marketplace-utils.ts` + `InstalledServerCard`. Tavily is a regular stdio MCP entry (`tavily-mcp` + `TAVILY_API_KEY`), not a special built-in sentinel anymore. Components are colocated under `src/components/features/mcp-page/` and reuse the existing `MCPServerForm` for the "Add custom server" / edit flow.
- MCP catalog runtime patching: `getMcpMarketplaceCatalog()` in `src/utils/mcp-marketplace-utils.ts` pipes every catalog entry through patch functions before the UI sees it. Two patches exist: `patchLinearEntry` (rewrites the deprecated Linear SSE endpoint to streamable HTTP) and `patchGitHubEntry` (rewrites the `docker run` transport to the native `github-mcp-server stdio` binary, only when `getDeploymentMode() === "docker"`). The `getDeploymentMode()` helper is exported from `src/api/agent-server-adapter.ts` and reads the `mode` field from the runtime services info. The Docker image pre-installs the `github-mcp-server` Go binary at `/usr/local/bin/github-mcp-server` via a dedicated Dockerfile download stage (`github-mcp-download`). This avoids a Docker-in-Docker requirement — GitHub is the only catalog entry that uses `docker` as its stdio command; all others use `npx` or `uvx`. When adding similar patches for other entries, follow the same pattern: guard on `entry.id`, check environment conditionally, spread immutably.

- Library packaging notes:
  - Public npm entrypoints now come from `src/index.ts` → `src/lib/index.ts`, with domain barrels under `src/components/{conversation,terminal,browser,files,settings,sidebar}/index.ts`.
  - `npm run build` remains the standalone app build (`react-router build`), while `npm run build:lib` runs `vite build` in library mode plus `tsc -p tsconfig.lib.json` to emit `.d.ts` files into `dist/`.
  - The library build relies on `vite.config.ts` with `BUILD_LIB=true`, preserved modules in `dist/`, and package `exports` entries that map root/subpaths to `dist/**/*.js` plus matching declaration files.
  - Declaration emit needs `src/library-env.d.ts` and the narrowed `tsconfig.lib.json`; broad `src/**/*.tsx` declaration builds pulled in route-only files and missed `?react`/window globals.
- Bundle/dev-graph hygiene (Tier 1 cleanup landed):
  - `src/i18n/translation.json` (~1 MB) is imported only by `src/i18n/resources.ts`, which `src/i18n/index.ts` re-exports as `translationResources` for the `@openhands/agent-canvas/i18n` subpath. The re-export is a `export … from` plus `/* @__PURE__ */` annotation, so rollup drops the JSON from the app build (prod `custom-toast-handlers` chunk: 909 KB -> 74 KB; `conversation` chunk: 728 KB -> 392 KB). Do not move the JSON import back into `src/i18n/index.ts` — that immediately re-bundles all translations into every chunk that imports `i18n`.
  - The environment-switch overlay is split: lightweight store/triggers live in `components/features/backends/environment-switch-store.ts`; the React component lives in `environment-switch-overlay.tsx` (re-exports the store API for back-compat). Eagerly-mounted callers (e.g. `backend-selector.tsx`) MUST import trigger helpers from the store, not the overlay file. The overlay is `React.lazy`'d from `routes/root-layout.tsx`.
  - Conditional UI is `React.lazy`'d to keep eager graphs small. Current examples include `AlertBanner` and `CommandMenu` in `root-layout.tsx`, `SettingsModal` in the sidebar, and backend/onboarding modals in `root.tsx`. Tests that assert on these mounted nodes may need `await screen.findByTestId(...)` / `waitFor(...)` instead of synchronous `getByTestId(...)`.
  - The terminal tab (`components/features/terminal/terminal.tsx`) is `React.lazy`'d in `conversation-tab-content.tsx` alongside the other tabs, so xterm + addon-fit + xterm.css don't enter the conversation route's eager graph (they ship as a separate `terminal-*.js` chunk now).
  - `components/conversation-events/chat/` and `components/features/command-menu/` deliberately have no barrel `index.ts`. Import deep paths (`./messages`, `./event-message-components/<name>`, `./event-content-helpers/should-render-event`, `command-menu/command-menu`) so Vite dev doesn't fan out a barrel.

- ESLint config (flat, ESLint 10): the project uses `eslint.config.js` (not `.eslintrc`) and runs on the pinned ESLint 10 version. `eslint-plugin-react@7.37.5` and `eslint-plugin-jsx-a11y@6.10.2` still declare peer ranges that exclude 10; targeted `package.json` overrides widen those ranges. The config supplies React's version explicitly instead of `"detect"` to avoid the React plugin's removed `context.getFilename()` call. Import rules come from `eslint-plugin-import-x` (the maintained fork of `eslint-plugin-import`) but are registered under both `import-x/` and `import/` prefixes via `plugins: { import: importXPlugin, ... }` so existing `// eslint-disable-next-line import/...` directives keep working. `linterOptions.reportUnusedDisableDirectives` is `"error"` for `src/**/*.{ts,tsx}` and remains `"warn"` for tooling outside source. Remove obsolete suppressions; still-needed narrow directives remain valid. The TS-overrides block has an `ignores: ["src/hooks/query/query-keys.ts"]` so the `no-restricted-syntax` rule banning raw `["settings", ...]` query keys doesn't fire on the file that defines the helpers themselves.

## Letter-spacing recipes

Named tracking recipes retain exact signed values: metadata 0.11px, label
0.01em, title -0.01em, heading -0.02em, auth-code 0.08em and device-code 0.3em.
Keep pixel metadata spacing independent of font size and the other values
relative to their element font. Register tracking names in cn's tracking theme
so caller overrides retain normal precedence without changing font or leading.
Do not approximate these metrics with nearby default tracking-scale values.

## Extended type scale

`text-4xs`, `text-xs-plus`, `text-sm-plus` and `text-title` retain existing
9px, 13px, 15px and 32px font sizes without setting line-height. Their names are
registered in cn's text-size theme so color classes stay independent and later
caller sizes or leading retain the same precedence as the former arbitrary
sizes. Keep the compiled-CSS and class-composition contracts when changing them.

## Fixed content columns

Static metadata rows use `metadata-grid-columns` (auto / 1fr); automation
summary rows use `automation-summary-columns` (auto / minmax(0, 1fr)); run-log
details use `sm:run-log-detail-columns` (5rem / minmax(0, 1fr), from 40rem).
These single-property utilities preserve intrinsic sizing and responsive scope.
They are static owner recipes, not caller className overrides.

- Executable plugin automations (`plugin_spec`) edit their configuration through the setup form's `pluginConfig` JSON field. The agent proposes that field through `automation_form_update`; only Save sends `config` and the trigger to the existing automation's PATCH endpoint. Preserve the plugin source, pins, and runtime fields. Gate configuration writes on the automation service's `pluginConfigUpdate` capability; older services display the configuration read-only.

## Existing Canvas background and accent roles

`bg-canvas-background` resolves exactly `--oh-background`; `text-on-accent`
resolves exactly `--oh-accent-foreground`. Add Models selects and shared primary
BrandButton/BrandBadge text retain these public roles, including host overrides.
Do not substitute similarly colored Canvas or HeroUI roles. Caller color and
font-size precedence stays covered by `cn` composition tests, and the scoped
library CSS contract verifies the exact variable declarations.

## Conversation-card and tab measurement placement

Conversation-card actions own the numeric top/right position, including the 320px flip estimate, 8px viewport gutter and scroll/resize updates. The portaled card menu applies those values through local CSS properties while its classes own fixed placement and z-index 100000. Keep the unportaled fallback and action behavior. The menu rejects inline appearance. `conversation-tabs-measure-offset` retains -10000px on the aria-hidden measurement row; it must stay laid out for overflow measurement. The tab owner rejects arbitrary values.

## Conversation summary widths

`conversation-preview-width` preserves the hover card's min(280px, 90vw) cap
while its existing rem width remains caller-independent. Overview metadata
keeps its 45% limit through `conversation-overview-value-width`, with truncation
on the same element. Both summary owners reject new arbitrary values.

## Image lightbox bounds

`image-lightbox-bounds` preserves the full-size image's `90vh` / `90vw` caps.
Keep object containment and dismissal with the lightbox; its owner rejects new
arbitrary values.

## Onboarding slide height

The LLM setup and Say hello slides share `onboarding-step-height`. Keep the
existing viewport-relative cap and rem offset so their content can scroll at
short heights. Both slides reject new arbitrary values.

## Home launcher spacing

The idle launcher uses `home-launcher-top-space` for its existing
`max(4rem, 28vh)` top padding. The active launch path owns its compact padding.
The Home launcher rejects new arbitrary values.

## Source lint-suppression maintenance

Unused ESLint disable directives fail lint in `src/**/*.{ts,tsx}`. Keep a narrow
suppression only while it actually suppresses a finding; removing a stale
comment must not change the control or its caller-owned props. Tooling outside
`src` retains warning severity during its separate cleanup. The shipped-config
probes in `__tests__/scripts/restyle-lint.test.ts` exercise stale source
directives, a still-active narrow suppression and the tooling boundary.

## Menu and help-link appearance contracts

ContextMenu callers own placement, dimensions, scrolling and row gaps. Surface,
border, radius, shadow, padding and typography stay in its existing theme/size
variants. HelpLink callers retain layout and text colors (including suffix text);
its size variants own font size, weight and line-height. The appearance guard
recognizes aliases and namespace imports for both primitives. Internal primitive
implementations keep their appearance exemption. These are contributor lint
boundaries; no runtime API or existing rendering changes.

## Pre appearance variants

Pre callers choose typography, background/text color, padding, radius and shadow
through the existing variants. Caller classes retain layout, scrolling and border
framing. Skills, hook content and system prompts use these variants without
changing their existing rendered classes. Aliased and namespace imports use the
same guard; primitive implementations retain their appearance exemption.

## Automation event list measurement

The event picker's measured max-height crosses into CSS through
`--automation-event-menu-height`; its class owns the max-height declaration.
Keep the 288px cap, 120px floor, 16px viewport gutter and open-only resize/scroll
listeners unchanged. The rendered menu's compiled CSS contract covers the bridge;
this does not add lint inspection of styles hidden inside prop getters or
imperative DOM style writes.


## Canvas App DOM colors

Canvas App view actions use `text-on-accent`, retaining the exact public
`--oh-accent-foreground` binding. `canvas-app-error-panel` preserves the old `bg-surface-card` fixed
`#0a0a0a` background in all themes; it is not replaced with a theme-varying
surface. Definition-site arbitrary/color scanning
covers these DOM class assignments. Keep session validation, trust, iframe
isolation, retry/revoke and external navigation behavior unchanged.

## Dropdown trigger appearance

Dropdown callers own dimensions, placement and declared text colors, including
text-color hover/focus states. The default trigger keeps its
shared form-control chrome; the sidebar variant owns the backend selector's
transparent surface, compact padding, hover fill and focus-within appearance.
Keep its h-10 dimension with the caller. The appearance guard recognizes aliases
and namespace imports from #/ui/dropdown/dropdown; primitive definitions retain
their appearance exemption. Preserve input text-inherit, filtering, selection,
menu placement and the hidden-trigger path. Caller layout utilities retain cn
precedence.

## Heading appearance contracts

H1, H2 and H3 own their font size, weight, tracking and leading. H1's compact
size preserves the device-verification title's existing text-2xl metrics; its
normal leading preserves the Home title's leading-normal treatment. Defaults
and semantic heading tags stay unchanged. Callers retain layout, text alignment,
title padding and text color, including modal close-button reserves.

The shipped no-restyle policy recognizes direct and aliased headings, attached
Typography.H1/H2/H3 and namespace imports. The locked plugin flattens attached
member names to TypographyH1/H2/H3 for contract matching. Primitive
implementations retain their appearance exemption. Rendered headings are checked
against the shipped scoped library stylesheet in the existing build contract.

## Body Typography appearance contracts

Text, Paragraph, CodeBlock and generic Typography own size, weight, font family,
leading, tracking, casing and font style through explicit variants. Caller classes
retain layout, padding, alignment, wrapping, truncation, text colors and motion.
The motion boundary deliberately preserves settings navigation's hover translation
and reduced-motion transition override. Direct, aliased, attached and namespace
imports share the same guard; primitive implementations keep their exemption.

Keep variant recipes after the existing semantic recipe in cn. Explicit size
utilities can clear the base leading through normal Tailwind merge precedence;
even an explicit text-sm caller is not redundant and migrates to size="sm".
Defaults and variant-derived tags (including existing generic/CodeBlock behavior)
stay unchanged. Menu caption/detail sizes preserve their original fixed 11px/10px
utilities and their existing merge behavior. The body/generic contracts explicitly
deny those custom utilities, including state and important modifiers, independently
of the locked plugin's custom utility/font-size classification. Keep those denies
and their probes rather than relying only on standard text-size coverage.

Rendered primitive variants are checked against the shipped scoped library CSS.
Consumer contracts cover settings headers, task text, menu details and navigation
motion; semantic and keyboard coverage exercise the real components.
