import type { CustomWebhook } from "#/api/automation-service/automation-service.api";
import type {
  AutomationEventOption,
  DeploymentCapabilities,
} from "#/manifests/types";

/**
 * The automation service's built-in providers. It reserves these as source
 * names, so a custom webhook never registers under one of them.
 */
export const BUILT_IN_EVENT_SOURCES: readonly string[] = [
  "github",
  "azure_devops",
  "bitbucket_data_center",
  "jira_dc",
];

/** How a custom webhook source must be registered to carry a provider's events. */
export interface CustomWebhookRequirements {
  eventKeyExpr: string;
  signatureHeader: string;
  signatureScheme: "standard_webhooks";
  /** The first provider release that signs webhook deliveries this way. */
  minimumVersion: string;
}

/**
 * What a custom webhook source must be registered with before a template for a
 * provider without a built-in source can read its payloads. The extensions
 * READMEs state these as setup steps (`skills/gitlab-mr-reviewer/README.md`):
 * the runner matches on GitLab's `object_kind` and the payload is only trusted
 * when GitLab signs it with a Standard Webhooks signing token.
 */
export const CUSTOM_WEBHOOK_REQUIREMENTS: Readonly<
  Record<string, CustomWebhookRequirements>
> = {
  gitlab: {
    eventKeyExpr: "object_kind",
    signatureHeader: "webhook-signature",
    signatureScheme: "standard_webhooks",
    minimumVersion: "19.0",
  },
};

export type EventSourceStatus =
  /** Registered the way the template's runner needs. */
  | { kind: "ready" }
  | { kind: "disabled" }
  /** A custom webhook registered some other way. */
  | { kind: "mismatch"; webhook: CustomWebhook }
  /** Another provider's built-in source, whose payloads the runner cannot read. */
  | { kind: "builtIn" }
  /** Received here, but how it was registered could not be read. */
  | { kind: "unchecked" }
  /** Not received here yet: it still has to be registered. */
  | { kind: "unregistered" };

/**
 * Where a template's chosen event source stands. Null when there is nothing
 * to say: no source yet, the deployment's sources are unknown, or the provider
 * has no registration requirements and the source is received.
 */
export function eventSourceStatus(
  source: string,
  provider: string | undefined,
  reported: readonly string[] | null,
  webhooks: readonly CustomWebhook[] | undefined,
): EventSourceStatus | null {
  const name = source.trim();
  if (!name || !reported) return null;
  const required = provider ? CUSTOM_WEBHOOK_REQUIREMENTS[provider] : undefined;
  if (name !== provider && BUILT_IN_EVENT_SOURCES.includes(name)) {
    return required ? { kind: "builtIn" } : null;
  }
  const webhook = webhooks?.find((item) => item.source === name);
  if (required && webhook) {
    if (!webhook.enabled) return { kind: "disabled" };
    const matches =
      webhook.event_key_expr.trim() === required.eventKeyExpr &&
      webhook.signature_scheme === required.signatureScheme;
    return matches ? { kind: "ready" } : { kind: "mismatch", webhook };
  }
  if (!reported.includes(name)) return { kind: "unregistered" };
  return required ? { kind: "unchecked" } : null;
}

/**
 * What Canvas knows about a built-in event source beyond what the automation
 * service reports: the shape of its webhook payload and a trigger that is
 * known to work. The setup form builds its test payload from the shape, and
 * the setup assistant's form tool describes both so a chat request lands on
 * the source's own event keys and a filter that has run, not a guess.
 */
export interface EventSourceGuide {
  label: string;
  /** Top-level payload field that names the event; its value is the event key. */
  eventKeyField: string;
  /** A payload shaped like the source's webhook for `eventKey`. */
  samplePayload: (eventKey?: string) => Record<string, unknown>;
  /**
   * A trigger that an automation template for the source ships or has
   * shipped, so it has been run.
   */
  reference?: {
    purpose: string;
    eventKey: string;
    filter: string;
    /** Example literals in `filter` and what a user puts in their place. */
    placeholders: Record<string, string>;
  };
}

// The references are the Data Center templates' triggers
// (OpenHands/extensions `automations/catalog/*-data-center-*`), with their
// form values replaced by the examples the templates' forms show. Bitbucket
// Data Center's is the code review template's trigger from extensions 0.39.0:
// it names the repository by project key and slug, which a chat request can
// supply, where the template now matches the clone URL its picker stores.
export const EVENT_SOURCE_GUIDES: Readonly<Record<string, EventSourceGuide>> = {
  jira_dc: {
    label: "Jira Data Center",
    eventKeyField: "webhookEvent",
    samplePayload: (eventKey) => ({
      webhookEvent: eventKey,
      issue: { key: "PROJ-1", fields: { summary: "Example issue" } },
      comment: { body: "Example comment" },
    }),
    reference: {
      purpose:
        "start when an issue in one project is created with a label or gets that label added",
      eventKey: "jira:issue_*",
      filter:
        "issue.fields.project.key == 'ENG' && ((webhookEvent == 'jira:issue_created' && contains(issue.fields.labels || `[]`, 'openhands')) || (webhookEvent == 'jira:issue_updated' && length(changelog.items[?field == 'labels' && contains(join('', [' ', to_string(toString), ' ']), ' openhands ') && !contains(join('', [' ', to_string(fromString), ' ']), ' openhands ')] || `[]`) > `0`))",
      placeholders: {
        ENG: "the Jira project key",
        openhands: "the label that starts a run",
      },
    },
  },
  bitbucket_data_center: {
    label: "Bitbucket Data Center",
    eventKeyField: "eventKey",
    samplePayload: (eventKey) => ({
      eventKey,
      pullRequest: {
        id: 1,
        title: "Example pull request",
        toRef: {
          displayId: "main",
          repository: { slug: "repo", project: { key: "PROJ" } },
        },
      },
    }),
    reference: {
      purpose:
        "review each non-draft pull request opened or updated in one repository",
      eventKey: "pr:*",
      filter:
        "(eventKey == 'pr:opened' || eventKey == 'pr:from_ref_updated') && pullRequest.draft != `true` && join('/', [pullRequest.toRef.repository.project.key, pullRequest.toRef.repository.slug]) == 'ENG/payments'",
      placeholders: {
        "ENG/payments":
          "the project key and repository slug from the repository's URL",
      },
    },
  },
};

/**
 * A source's entry in a per-source catalog. Custom source names are free
 * text, so a name such as `constructor` must not resolve to an inherited
 * property of the catalog object.
 */
function sourceCatalogEntry<T>(
  catalog: Record<string, T[]> | undefined,
  source: string,
): T[] | null {
  const entry = catalog && Object.hasOwn(catalog, source) && catalog[source];
  return Array.isArray(entry) ? entry : null;
}

/** The event key patterns a deployment reports for one source, if any. */
export function reportedEventKeys(
  capabilities: DeploymentCapabilities | undefined,
  source: string,
): string[] | null {
  if (capabilities?.eventTypesBySource) {
    return sourceCatalogEntry(capabilities.eventTypesBySource, source);
  }
  // Older services list GitHub's only.
  return source === "github" ? (capabilities?.eventTypes ?? null) : null;
}

/** The friendly event choices a deployment suggests for one source. */
export function reportedEventOptions(
  capabilities: DeploymentCapabilities | undefined,
  source: string,
): AutomationEventOption[] {
  return sourceCatalogEntry(capabilities?.eventOptionsBySource, source) ?? [];
}

function describeEventSource(
  capabilities: DeploymentCapabilities,
  source: string,
): string {
  const guide = EVENT_SOURCE_GUIDES[source];
  const keys = reportedEventKeys(capabilities, source);
  const parts = [
    `* ${source}${guide ? ` (${guide.label})` : ""}:`,
    keys?.length
      ? `event keys ${keys.join(", ")}.`
      : "any event key the source delivers.",
  ];
  const options = reportedEventOptions(capabilities, source);
  if (options.length) {
    parts.push(
      `Suggested events: ${options.map((option) => `${option.label} (${option.key})`).join(", ")}.`,
    );
  }
  if (guide) {
    parts.push(`The payload names the event in "${guide.eventKeyField}".`);
  }
  if (guide?.reference) {
    const { purpose, eventKey, filter, placeholders } = guide.reference;
    const replacements = Object.entries(placeholders)
      .map(([literal, meaning]) => `${literal} with ${meaning}`)
      .join(" and ");
    parts.push(
      `Tested trigger to ${purpose}: eventKey "${eventKey}" with eventFilter ${filter}`,
      `Replace ${replacements}; keep the rest of the filter as it is.`,
    );
  }
  return parts.join(" ");
}

/**
 * The event trigger section of the setup assistant's form tool description.
 *
 * The deployment decides which sources exist, so the section is built from
 * its capabilities at conversation start. Without them the assistant is told
 * to ask rather than guess a source.
 */
export function describeEventSources(
  capabilities: DeploymentCapabilities | null | undefined,
): string {
  if (!capabilities) {
    return "This deployment's event sources could not be read. Ask the user which integration delivers the event before filling eventSource, and keep eventKey and eventFilter empty unless they supply them.";
  }
  if (capabilities.eventSources.length === 0) {
    return 'This deployment delivers no webhook events, so event triggers are unavailable: use triggerKind "cron".';
  }
  return [
    "Event sources on this deployment (use exactly these eventSource values):",
    ...capabilities.eventSources.map((source) =>
      describeEventSource(capabilities, source),
    ),
  ].join("\n");
}
