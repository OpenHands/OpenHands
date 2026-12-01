import {
  AUTOMATION_CATALOG,
  type AutomationTriggerKind,
  type RecommendedAutomation,
} from "@openhands/extensions/automations";
import {
  SKILLS_CATALOG,
  type SkillCatalogEntry,
} from "@openhands/extensions/skills";
import type { LucideIcon } from "lucide-react";
import { MANIFEST_ICON_BY_SLUG } from "#/components/features/manifest/manifest-icons";
import { interpolateValues } from "#/manifests/manifest-template";
import type { Automation } from "#/types/automation";

/**
 * Reading a published automation catalog entry.
 *
 * The catalog states each thing once and leaves the rest to be derived, so an
 * entry no longer carries its own launch command or a flat list of required
 * integration ids. This module is the single place that performs those
 * derivations, so the components consuming the catalog stay unaware of how it
 * is shaped.
 */

const SKILL_BY_NAME = new Map<string, SkillCatalogEntry>(
  SKILLS_CATALOG.map((skill) => [skill.name, skill]),
);

/**
 * The glyph a card shows in place of its integration logos, or null when it
 * has none to show and the logos speak for it.
 *
 * An entry naming the service it talks to is recognised by that service's
 * logo; one whose identity is the work itself declares a slug instead. The
 * lookup is a guard as much as a mapping — the catalog is published elsewhere,
 * so a slug this host has no artwork for falls back rather than rendering
 * nothing.
 */
export function getAutomationIcon(
  automation: RecommendedAutomation,
): LucideIcon | null {
  const slug = automation.icon;
  if (!slug) return null;
  return (
    (MANIFEST_ICON_BY_SLUG as Record<string, LucideIcon | undefined>)[slug] ??
    null
  );
}

/** Every integration the entry declares, in declaration order. */
export function getIntegrationIds(automation: RecommendedAutomation): string[] {
  return Object.keys(automation.requires.integrations);
}

/**
 * Integrations an entry authenticates through its own setup form. A worker
 * whose form asks for `githubTokenSecret` reads its GitHub token from that
 * saved secret, so it needs neither a GitHub MCP server nor a connected
 * account before it can be set up.
 */
export function getSelfAuthenticatedIntegrationIds(entry: {
  setup?: { form: { args: Record<string, unknown> } };
}): string[] {
  return entry.setup?.form.args.githubTokenSecret ? ["github"] : [];
}

/**
 * The integrations that must be connected before this automation is set up:
 * the required ones, less those its setup form authenticates itself.
 */
export function getBlockingIntegrationIds(
  automation: RecommendedAutomation,
): string[] {
  const selfAuthenticated = getSelfAuthenticatedIntegrationIds(automation);
  return getRequiredIntegrationIds(automation).filter(
    (id) => !selfAuthenticated.includes(id),
  );
}

/**
 * The integrations that gate this automation. One marked `required: false` can
 * be connected later, during setup, so it is still worth showing on the card
 * but must never stand between the user and a launch.
 */
export function getRequiredIntegrationIds(
  automation: RecommendedAutomation,
): string[] {
  return Object.entries(automation.requires.integrations)
    .filter(([, requirement]) => requirement.required !== false)
    .map(([id]) => id);
}

/**
 * Every integration a template is about, for filtering: the ones it declares
 * plus the git provider of any repository picker in its setup form. Several
 * GitHub templates declare no integration (their worker uses the connected
 * account's token) and are GitHub only by that picker.
 */
export function getTemplateIntegrationIds(
  automation: RecommendedAutomation,
): string[] {
  const ids = getIntegrationIds(automation);
  for (const field of Object.values(automation.setup?.form.args ?? {})) {
    if (
      field.type === "repo-picker" &&
      field.provider &&
      !ids.includes(field.provider)
    ) {
      ids.push(field.provider);
    }
  }
  return ids;
}

/** The integration whose logo stands for a built-in provider of another name. */
const BUILT_IN_LOGO_IDS: Readonly<Record<string, string>> = {
  bitbucket_data_center: "bitbucket",
  jira_dc: "jira",
};

/**
 * The integration catalog id whose logo stands for a provider name, such as
 * a built-in integration or an automation's event source.
 */
export function getIntegrationLogoId(name: string): string {
  return BUILT_IN_LOGO_IDS[name] ?? name;
}

/**
 * The integrations whose logos stand for a template on its card: the ones it
 * is about, then the built-in integrations it requires. Templates that use
 * the connected git account declare no integration and are recognised by
 * their repository picker; the Data Center templates only by their built-ins.
 */
export function getTemplateLogoIds(
  automation: RecommendedAutomation,
): string[] {
  const ids = getTemplateIntegrationIds(automation);
  for (const name of getRequiredBuiltInIntegrations(automation)) {
    const id = getIntegrationLogoId(name);
    if (!ids.includes(id)) ids.push(id);
  }
  return ids;
}

export type TemplateTriggerKind = AutomationTriggerKind;

const TEMPLATE_TRIGGER_KINDS: readonly TemplateTriggerKind[] = [
  "cron",
  "event",
];

function isTemplateTriggerKind(value: unknown): value is TemplateTriggerKind {
  return TEMPLATE_TRIGGER_KINDS.includes(value as TemplateTriggerKind);
}

/**
 * How a template runs once created. A setup form states it as the keys of
 * `setup.form.triggers`; an entry without one may state it as a top-level
 * `triggers` list, read off the raw entry because the pinned package may
 * predate the field. Empty when the catalog says nothing, so the card shows
 * no badge and only a trigger filter leaves it out.
 */
export function getTemplateTriggerKinds(
  automation: RecommendedAutomation,
): TemplateTriggerKind[] {
  const formTriggers = automation.setup?.form.triggers;
  if (formTriggers) {
    return Object.keys(formTriggers).filter(isTemplateTriggerKind);
  }
  const { triggers } = automation as unknown as Record<string, unknown>;
  return Array.isArray(triggers) ? triggers.filter(isTemplateTriggerKind) : [];
}

/**
 * Catalog entries an OpenHands Enterprise install does not offer: each one
 * overlaps a built-in integration, depends on a user-managed secret, or is
 * covered by the Create Automation UI. They stay in the catalog for OpenHands
 * Cloud and local backends.
 */
const SELF_HOSTED_HIDDEN_AUTOMATION_IDS: ReadonlySet<string> = new Set([
  "github-repo-monitor",
  "slack-standup-digest",
  "github-issue-triage",
  "github-delivery-watchdog",
  "github-stale-ci-pr-closer",
  "custom-automation",
]);

/** Integration ids that are also an instance's built-in git providers. */
const GIT_PROVIDER_INTEGRATION_IDS: ReadonlySet<string> = new Set([
  "github",
  "gitlab",
  "bitbucket",
]);

/**
 * The git providers a template is about, by integration id: the ones it
 * declares and the provider of its repository picker.
 */
export function getTemplateGitProviderIds(
  automation: RecommendedAutomation,
): string[] {
  return getTemplateIntegrationIds(automation).filter((id) =>
    GIT_PROVIDER_INTEGRATION_IDS.has(id),
  );
}

/** Every git provider an instance can report as built in. */
const BUILT_IN_GIT_PROVIDER_IDS: ReadonlySet<string> = new Set([
  ...GIT_PROVIDER_INTEGRATION_IDS,
  "bitbucket_data_center",
  "azure_devops",
]);

/** The built-in Jira integrations: Jira Cloud and Jira Data Center. */
const JIRA_BUILT_IN_IDS: ReadonlySet<string> = new Set(["jira", "jira_dc"]);

/** The most templates the Suggested group shows. */
export const SUGGESTED_TEMPLATE_LIMIT = 8;

/**
 * Integration ids that reach only Jira Cloud, never Jira Data Center. The
 * `atlassian` MCP server is absent: it also serves Jira Data Center.
 */
const JIRA_CLOUD_INTEGRATION_IDS: ReadonlySet<string> = new Set([
  "atlassian-rovo",
  "jira",
]);

/** Product names for the built-in integrations an instance reports. */
export const BUILT_IN_INTEGRATION_NAMES: Readonly<Record<string, string>> = {
  github: "GitHub",
  gitlab: "GitLab",
  bitbucket: "Bitbucket Cloud",
  bitbucket_data_center: "Bitbucket Data Center",
  azure_devops: "Azure DevOps",
  jira: "Jira Cloud",
  jira_dc: "Jira Data Center",
  linear: "Linear",
  slack: "Slack",
};

/** What the active backend says about the integrations built into it. */
export interface InstanceIntegrations {
  /** The cloud web-client config's `feature_flags.deployment_mode`. */
  deploymentMode: string | null | undefined;
  /**
   * The built-in integrations the instance enables, by provider name, or null
   * while unknown (local backends, loading, an unreadable config).
   */
  builtInIntegrations: ReadonlySet<string> | null | undefined;
  /**
   * Catalog integration ids the user has set up themselves: installed MCP
   * servers and connected git providers. Known on every backend.
   */
  connectedIntegrations?: ReadonlySet<string> | null;
}

/**
 * The built-in integrations an entry cannot run without, read off the raw
 * entry because the pinned package may predate the field.
 */
export function getRequiredBuiltInIntegrations(
  automation: RecommendedAutomation,
): string[] {
  const { builtInIntegrations } = automation.requires as unknown as Record<
    string,
    unknown
  >;
  return Array.isArray(builtInIntegrations)
    ? builtInIntegrations.filter(
        (id): id is string => typeof id === "string" && id.length > 0,
      )
    : [];
}

/**
 * The built-in integrations, by provider name, a template works with: the ones
 * it requires, and the ones its integrations or repository picker name.
 */
function getUsedBuiltInIntegrations(
  automation: RecommendedAutomation,
): string[] {
  const used = getRequiredBuiltInIntegrations(automation);
  for (const id of getTemplateIntegrationIds(automation)) {
    if (JIRA_CLOUD_INTEGRATION_IDS.has(id)) used.push("jira");
    else if (Object.hasOwn(BUILT_IN_INTEGRATION_NAMES, id)) used.push(id);
  }
  return [...new Set(used)];
}

/**
 * The built-in integrations an OpenHands Enterprise instance clearly uses
 * something else for: a git provider it does not configure while it does
 * configure another, or Jira Cloud on an instance that uses Jira Data Center
 * instead (reported as `jira`). An instance that reports no git provider gives
 * no such evidence, so its templates keep their default place. An integration
 * the user has connected themselves never counts as missing. Empty when the
 * instance looks ready for the template.
 */
function getMissingIntegrations(
  automation: RecommendedAutomation,
  builtIns: ReadonlySet<string>,
  connected: ReadonlySet<string>,
): string[] {
  const reportsGitProvider = [...builtIns].some((id) =>
    BUILT_IN_GIT_PROVIDER_IDS.has(id),
  );
  const reportsJira = builtIns.has("jira") || builtIns.has("jira_dc");
  // A built-in integration the template declares counts as missing only when
  // the instance reports another of its kind (a different git provider, or
  // the other Jira); otherwise there is no evidence either way.
  const missing = getRequiredBuiltInIntegrations(automation).filter(
    (id) =>
      !builtIns.has(id) &&
      ((BUILT_IN_GIT_PROVIDER_IDS.has(id) && reportsGitProvider) ||
        (JIRA_BUILT_IN_IDS.has(id) && reportsJira)),
  );
  // An integration the template can start without never counts against it.
  const required = getRequiredIntegrationIds(automation);
  const ids = getTemplateIntegrationIds(automation).filter(
    (id) =>
      !connected.has(id) &&
      (required.includes(id) || !getIntegrationIds(automation).includes(id)),
  );
  for (const id of ids) {
    if (
      reportsGitProvider &&
      GIT_PROVIDER_INTEGRATION_IDS.has(id) &&
      !builtIns.has(id)
    ) {
      missing.push(id);
    }
  }
  const usesJiraDcOnly = builtIns.has("jira_dc") && !builtIns.has("jira");
  if (usesJiraDcOnly && ids.some((id) => JIRA_CLOUD_INTEGRATION_IDS.has(id))) {
    missing.push("jira");
  }
  return [...new Set(missing)];
}

/** How the active backend should offer the catalog. */
export interface AutomationAvailability {
  /** Entries this backend never offers. */
  hidden: ReadonlySet<string>;
  /**
   * Entries an Enterprise instance does not appear to support, with the
   * built-in integrations each seems to lack, by provider name. They are still
   * offered, after the ones the instance looks ready for, because the
   * instance's report of its integrations is a hint rather than a guarantee.
   */
  unlikely: ReadonlyMap<string, readonly string[]>;
  /**
   * Entries that use something already set up — one of an Enterprise
   * instance's built-in integrations, or an MCP server or git provider the
   * user has connected — with the ids each uses.
   */
  suggested: ReadonlyMap<string, readonly string[]>;
}

/**
 * Which catalog entries to hide, suggest and rank last on the active backend.
 *
 * A self-hosted (Enterprise) instance hides the entries it does not offer at
 * all; every other entry, Data Center ones included, is offered everywhere.
 * On every backend, an entry using an MCP server or git provider the
 * user has connected is suggested. Once an Enterprise instance's integrations
 * are known, an entry using one of them is suggested too, and one the instance
 * clearly uses something else for is ranked last rather than hidden.
 */
export function getAutomationAvailability(
  {
    deploymentMode,
    builtInIntegrations,
    connectedIntegrations,
  }: InstanceIntegrations,
  catalog: readonly RecommendedAutomation[] = AUTOMATION_CATALOG,
): AutomationAvailability {
  const isSelfHosted = deploymentMode === "self_hosted";
  const knownSelfHosted = isSelfHosted ? builtInIntegrations : null;
  const hidden = new Set(
    isSelfHosted ? SELF_HOSTED_HIDDEN_AUTOMATION_IDS : undefined,
  );
  const unlikely = new Map<string, readonly string[]>();
  const suggested = new Map<string, readonly string[]>();
  const connected = connectedIntegrations ?? new Set<string>();
  for (const automation of catalog) {
    if (hidden.has(automation.id)) continue;
    const missing = knownSelfHosted
      ? getMissingIntegrations(automation, knownSelfHosted, connected)
      : [];
    if (missing.length > 0) {
      unlikely.set(automation.id, missing);
      continue;
    }
    const used = [
      ...(knownSelfHosted
        ? getUsedBuiltInIntegrations(automation).filter((id) =>
            knownSelfHosted.has(id),
          )
        : []),
      ...getTemplateIntegrationIds(automation).filter((id) =>
        connected.has(id),
      ),
    ];
    if (used.length > 0) suggested.set(automation.id, [...new Set(used)]);
  }
  return { hidden, unlikely, suggested };
}

/**
 * The entries in their offered order: the ones the instance looks ready for,
 * then the ones it does not appear to support, each in their existing order.
 */
export function rankByAvailability<T extends { id: string }>(
  automations: readonly T[],
  unlikely: ReadonlyMap<string, readonly string[]> | undefined,
): T[] {
  if (!unlikely?.size) return [...automations];
  return [
    ...automations.filter((automation) => !unlikely.has(automation.id)),
    ...automations.filter((automation) => unlikely.has(automation.id)),
  ];
}

/** The Templates page's two groups, each in its offered order. */
export interface SuggestedTemplates<T> {
  suggested: T[];
  more: T[];
}

/**
 * Splits entries into the suggested ones and the rest. Suggested are the ones
 * using something already set up, then the featured ones the instance looks
 * ready for, up to `SUGGESTED_TEMPLATE_LIMIT`; with nothing set up, that is
 * just the featured ones. The rest keep their order, with those the instance
 * does not appear to support last.
 */
export function splitBySuggestion<T extends { id: string }>(
  automations: readonly T[],
  isFeatured: (automation: T) => boolean,
  {
    suggested,
    unlikely,
  }: Partial<Pick<AutomationAvailability, "suggested" | "unlikely">>,
): SuggestedTemplates<T> {
  const matched = automations.filter(({ id }) => suggested?.has(id));
  const featured = automations.filter(
    (automation) =>
      !suggested?.has(automation.id) &&
      !unlikely?.has(automation.id) &&
      isFeatured(automation),
  );
  const chosen = new Set(
    [...matched, ...featured].slice(0, SUGGESTED_TEMPLATE_LIMIT),
  );
  return {
    suggested: [...chosen],
    more: rankByAvailability(
      automations.filter((automation) => !chosen.has(automation)),
      unlikely,
    ),
  };
}

/**
 * The command that invokes this automation's skill, or null when that skill is
 * invoked by description instead.
 *
 * The command is declared once, in the owning skill's own `triggers`; the
 * catalog names that skill only where it differs from the entry id.
 */
export function findAutomationCommand(
  automation: Pick<RecommendedAutomation, "id" | "skill">,
): string | null {
  const skill = SKILL_BY_NAME.get(automation.skill ?? automation.id);
  return skill?.triggers[0] ?? null;
}

/**
 * What launching an automation card hands to the agent.
 *
 * The resolved command is passed through as-is: API routing (host, auth) is
 * discovered by the agent at runtime from `<RUNTIME_SERVICES>` in the system
 * prompt, and the skills themselves carry the instructions for reading that
 * block. An automation whose skill declares no command has the request spelled
 * out instead. Both are instructions to the agent rather than user-facing UI
 * copy, so they are intentionally in English and not localized.
 */
export function getAutomationLaunchPrompt(
  automation: RecommendedAutomation,
): string {
  return (
    findAutomationCommand(automation) ??
    `Set up the ${automation.name} automation`
  );
}

const CATALOG_ENTRY_BY_ID = new Map<string, RecommendedAutomation>(
  AUTOMATION_CATALOG.map((entry) => [entry.id, entry]),
);

/** Rejects markup the same way the catalog schema's copy rule does. */
const MARKUP_PATTERN = /<[A-Za-z/!]/;

/** Every `{{` an impact phrase opens must be the count placeholder. */
const FOREIGN_PLACEHOLDER_PATTERN = /\{\{(?!count\}\})/;

const COUNT_PLACEHOLDER = "{{count}}";

interface AutomationImpactCopy {
  one: string;
  other: string;
}

function isImpactPhrase(value: unknown): value is string {
  return (
    typeof value === "string" &&
    value.length > 0 &&
    !MARKUP_PATTERN.test(value) &&
    !FOREIGN_PLACEHOLDER_PATTERN.test(value)
  );
}

/**
 * The entry's `impact` value statement, or null when it declares none this
 * host can honor. The catalog is published elsewhere, so the field is read
 * off the raw entry and validated here rather than trusted from the package
 * types — which also keeps this module compiling against a pinned package
 * that predates the field. A basis other than `completed-runs` is a counter
 * this host does not know how to compute, so it renders nothing rather than
 * a number the phrase was not written for.
 */
function readImpactCopy(
  entry: RecommendedAutomation,
): AutomationImpactCopy | null {
  const { impact } = entry as unknown as Record<string, unknown>;
  if (typeof impact !== "object" || impact === null) return null;
  const { basis, one, other } = impact as Record<string, unknown>;
  if (basis !== "completed-runs") return null;
  if (!isImpactPhrase(one) || !isImpactPhrase(other)) return null;
  if (!other.includes(COUNT_PLACEHOLDER)) return null;
  return { one, other };
}

/**
 * The catalog entry an installed automation was created from, via the
 * `template` provenance its setup stored — the only join back to the catalog.
 * Null for automations without provenance: imports, agent-built ones, and
 * entries whose setup publishes no version.
 */
function getAutomationTemplateEntry(
  automation: Automation,
): RecommendedAutomation | null {
  const metadata = automation.preset_metadata;
  if (typeof metadata !== "object" || metadata === null) return null;
  const { template } = metadata as Record<string, unknown>;
  if (typeof template !== "object" || template === null) return null;
  const { id } = template as Record<string, unknown>;
  if (typeof id !== "string" || id.length === 0) return null;
  return CATALOG_ENTRY_BY_ID.get(id) ?? null;
}

/**
 * What the template an automation was created from says about it: the
 * catalog description and, when the entry ships one, its Mermaid diagram.
 * Null without template provenance. Read live from the pinned catalog, so a
 * reworded template reaches every automation created from it.
 */
export function getAutomationTemplateOverview(
  automation: Automation,
): { description: string; diagram: string | null } | null {
  const entry = getAutomationTemplateEntry(automation);
  if (!entry) return null;
  return { description: entry.description, diagram: getEntryDiagram(entry) };
}

/**
 * A catalog entry's Mermaid diagram, or null. The field is newer than some
 * catalog releases and is published data, so it is read guarded.
 */
export function getEntryDiagram(entry: object): string | null {
  const { diagram } = entry as { diagram?: unknown };
  return typeof diagram === "string" && diagram.length > 0 ? diagram : null;
}

/**
 * The value statement an automation card shows for its completed runs, or
 * null when there is nothing defensible to say: no template provenance, no
 * honored `impact` declaration, an unknown count (older service with more
 * history than the sample), or a count of zero — absence, never a zero-value
 * claim. Provenance persists across prompt edits, so a reworked automation
 * keeps its template's phrase; the phrases are run-shaped, which keeps them
 * true for as long as the automation runs at all.
 */
export function resolveAutomationImpactStatement(
  automation: Automation,
  completedTotal: number | null,
): string | null {
  if (completedTotal === null || completedTotal < 1) return null;
  const entry = getAutomationTemplateEntry(automation);
  if (!entry) return null;
  const copy = readImpactCopy(entry);
  if (!copy) return null;
  const phrase = completedTotal === 1 ? copy.one : copy.other;
  return interpolateValues(phrase, { count: completedTotal.toLocaleString() });
}
