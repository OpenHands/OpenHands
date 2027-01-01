import type { MetricFooter } from "#/types/factory-cards";

export interface AutomationTrigger {
  /**
   * Trigger kind. Known values are the schedule aliases "cron" / "schedule"
   * (time-based) and "event" (webhook/event-driven). Kept as `string` rather
   * than a closed union on purpose: the backend emits more than one
   * scheduled-trigger alias and may introduce new kinds, so UI code branches
   * on `type === "event"` and treats every other value as a schedule.
   */
  type: string;
  /** Cron expression (schedule triggers only). */
  schedule?: string;
  /** Human-readable schedule description (schedule triggers only). */
  schedule_human?: string;
  /** IANA timezone name (schedule triggers only). */
  timezone?: string;
  /** Event source, e.g. "github" (event triggers only). */
  source?: string;
  /** Event key pattern(s) to match, e.g. "pull_request.opened" or ["push", "release.*"]. */
  on?: string | string[];
  /** JMESPath filter expression evaluated against the raw webhook payload. */
  filter?: string;
  /**
   * Where a matching event goes (event triggers only): `"dispatch_run"`
   * (default) starts a new run, `"continue_conversation"` resumes the
   * conversation an earlier event started.
   */
  destination?: string;
}

/**
 * A repository an automation clones before it runs, as the preset API stores
 * it in `preset_metadata.repos[]` (the SDK's `RepoSource`).
 */
export interface AutomationRepository {
  /** Full git URL, or the `owner/repo` shorthand. */
  url: string;
  /** Branch, tag or commit to check out; absent uses the default branch. */
  ref?: string;
  /** Git provider that authenticates the clone; required for the shorthand. */
  provider?: string;
}

export type AutomationState = "ACTIVE" | "INACTIVE" | "DRAFT";

/** The service generates this bundle at dispatch time, so it cannot be downloaded. */
export const PLUGIN_SPEC_RUNTIME_TARBALL_PATH = "plugin-spec://runtime";

/**
 * `POST /v1/{id}/run-as` body: hand the automation to a service account of
 * the org, or back to the caller (managers only).
 */
export type ChangeRunAsRequest =
  { to: "service"; service_account_id: string } | { to: "self" };

/** What kind of identity an automation runs as. */
export type AutomationRunAsKind = "user" | "service";

/**
 * Who in the organization can see an automation: every member, or only the
 * person it runs as plus Owners and Admins.
 */
export type AutomationVisibility = "organization" | "private";

export interface AutomationPluginSpec {
  plugin: { source: string; ref?: string; repo_path?: string };
  config: Record<string, unknown>;
}

export type AutomationUpdate = Partial<Automation> & {
  config?: Record<string, unknown>;
};

export interface Automation {
  plugin_spec?: AutomationPluginSpec | null;
  id: string;
  name: string;
  /** The factory this automation belongs to, or null/absent when it has none. */
  factory_id?: string | null;
  trigger: AutomationTrigger;
  enabled: boolean;
  /** Backend automation lifecycle state. Prefer this over deprecated `enabled` when present. */
  state?: AutomationState | string | null;
  /**
   * Human-readable reason the automation was last disabled (the latest
   * disablement event overwrites this). Mirrors the automation service's
   * `AutomationResponse.disabled_reason`. `null`/absent for enabled automations
   * or an automation service older than the release that started recording it.
   */
  disabled_reason?: string | null;
  /**
   * Structured disablement metadata from the automation service
   * (`AutomationResponse.disabled_detail`): `{reason, source, run_id, ...}`
   * plus rule-specific fields (threshold, consecutive counts, status_detail).
   * Used to tell user-initiated ("manual") disables from automatic ones
   * (consecutive failures, permanent config faults).
   */
  disabled_detail?: {
    reason?: string;
    source?: string;
    run_id?: string | null;
    [key: string]: unknown;
  } | null;
  /** UTC timestamp the automation was last disabled. */
  disabled_at?: string | null;
  /**
   * UUID of the identity the automation runs as: a person, or a service
   * account (see `run_as_kind`). Usually the creator for a person, but not
   * after a manager changes it to run as themselves (`created_by_user_id`
   * keeps the creator). The frontend uses it for the "creator escape hatch":
   * a member (view-only) may still edit automations that run as them without
   * `manage_automations`.
   */
  user_id?: string;
  /**
   * What `user_id` identifies: a person (`user`) or a service account
   * (`service`). Absent on an automation service older than run-as; treat it
   * as `user`.
   */
  run_as_kind?: AutomationRunAsKind;
  /**
   * UUID of the person who created the automation. It differs from `user_id`
   * when the automation runs as a service account. Absent on an automation
   * service older than run-as.
   */
  created_by_user_id?: string;
  /**
   * Who can see the automation. Only one that runs as a person can be
   * `private`. Absent on an automation service older than visibility; treat
   * it as `organization`.
   */
  visibility?: AutomationVisibility;
  /**
   * All Hands Mode: every member of the organization can send follow-up
   * messages to the conversations this automation's runs start. Only an
   * automation that runs as a service account can have it on. Absent on an
   * automation service older than All Hands Mode; treat it as off.
   */
  all_hands_mode?: boolean;
  /**
   * Single repository in the import/export file's shape. The automation
   * service does not return it; read `repositories` for what an automation
   * clones.
   */
  repository?: string;
  /** Saved agent profile controlling model, tools, and selected secrets. */
  agent_profile_id?: string | null;
  /** LLM/model profile name used when no agent profile is selected. */
  model?: string | null;
  /**
   * Author-written Markdown explaining what the automation does. A
   * ```mermaid block in it renders as a diagram on the detail page.
   */
  description?: string | null;
  /**
   * Maximum run time in seconds. `null`/omitted uses the server default
   * (600s, 10 min); the deployment reports the maximum it accepts.
   */
  timeout?: number | null;
  /**
   * Leave the run's sandbox for runtime TTL cleanup instead of deleting it
   * when the run finishes. The service forces it on for
   * `continue_conversation` triggers. Absent from an automation service that
   * does not expose it.
   */
  keep_alive?: boolean | null;
  /**
   * Run budget in USD: each run stops once its LLM cost reaches it, so the
   * last step can cross it. Only a built-in prompt automation whose runs start
   * a fresh conversation takes one. `null` means none; absent from an
   * automation service that does not advertise `maxBudgetPerRun`. In a PATCH,
   * a number sets it, `null` clears it and omitting it keeps it.
   */
  max_budget_per_run?: number | null;

  created_at: string;
  updated_at: string;
  prompt: string | null;
  /**
   * Shell command the automation service runs in the unpacked bundle's root
   * (e.g. `python main.py`). Mirrors `AutomationResponse.entrypoint`; the
   * detail page uses it to point out which bundle file is the script.
   */
  entrypoint?: string;
  /** Service-owned upload identifier/path for custom automation bundles. */
  tarball_path?: string | null;
  /** Optional setup script path inside the custom automation bundle. */
  setup_script_path?: string | null;
  branch?: string;
  /**
   * Every repository the automation clones. The service layer derives it on
   * read from `preset_metadata.repos` (or the top-level `repository`/`branch`
   * when there is no metadata); the service has no top-level field for it.
   */
  repositories?: AutomationRepository[];
  /**
   * Plugin sources (e.g. `github:owner/repo`). The service layer fills it on
   * read from `preset_metadata.plugins[].source`; a record without that
   * metadata keeps its own list.
   */
  plugins?: string[];
  notification?: string;
  timezone?: string;
  last_triggered_at?: string | null;
  /**
   * Service-owned preset state, returned verbatim. The GUI reads the
   * `template` provenance block inside it ({id, version, config}, written at
   * setup time) only through the guarded helper in
   * `#/utils/automation-catalog`, and `repos`/`plugins` only through
   * `#/utils/automation-preset-sources`.
   */
  preset_metadata?: Record<string, unknown> | null;
  /**
   * Labels the creator groups automations by, normalized by the automation
   * service. Absent from an automation service older than tag support.
   */
  tags?: string[];
}

/** One of the org's tags and how many live automations carry it. */
export interface AutomationTagCount {
  tag: string;
  count: number;
}

/**
 * The bundle an export file carries for an automation that runs a script
 * instead of a prompt, so an import can upload it again.
 */
export interface AutomationScriptBundle {
  /** Shell command the service runs in the unpacked bundle's root. */
  entrypoint: string;
  /** Optional setup script path inside the bundle. */
  setup_script_path?: string;
  /** The bundle exactly as the service stores it (a gzipped tar), base64-encoded. */
  tarball_base64: string;
}

export type AutomationSpec = Omit<
  Automation,
  | "id"
  | "created_at"
  | "updated_at"
  | "last_triggered_at"
  | "preset_metadata"
  | "repositories"
  | "entrypoint"
  | "disabled_reason"
  | "disabled_detail"
  | "disabled_at"
> & {
  /** Present for a script automation, whose `prompt` is null. */
  script?: AutomationScriptBundle;
};

/** The envelope constants come from the interface manifest's import/export spec. */
export interface AutomationExportFile {
  version: number;
  kind: string;
  spec: AutomationSpec;
}

export interface AutomationsResponse {
  automations: Automation[];
  total: number;
}

/**
 * Mirrors the list endpoint's `run_as` query param: automations that run as
 * the caller (`me`), as another person (`others`), or as a service account
 * (`service`).
 */
export type AutomationRunAsFilter = "me" | "others" | "service";

/** Mirrors `RunStatus` in the automation service's OpenAPI schema. */
export enum AutomationRunStatus {
  PENDING = "PENDING",
  RUNNING = "RUNNING",
  COMPLETED = "COMPLETED",
  FAILED = "FAILED",
  CANCELLED = "CANCELLED",
  SKIPPED = "SKIPPED",
}

export type AutomationTaskOutcomeStatus =
  "success" | "partial_success" | "blocked" | "failed" | "unknown";

export interface AutomationFinishToolResponse {
  status?: AutomationTaskOutcomeStatus | string;
  outcome_summary?: string;
  [key: string]: unknown;
}

export interface AutomationRunMetadata {
  finish_tool_response?: AutomationFinishToolResponse | string | null;
  [key: string]: unknown;
}

export interface AutomationRunStatusDetail {
  phase?: string;
  kind?: string;
  detail?: string;
  formatted_detail?: string;
  transient?: boolean;
  source?: string;
  operation?: string;
  code?: string;
  status_code?: number;
  [key: string]: unknown;
}

export interface AutomationRun {
  id: string;
  status: AutomationRunStatus;
  conversation_id: string | null;
  /**
   * ID of the bash command that ran the automation inside the agent-server
   * sandbox. Used to fetch run logs from
   * `/api/bash/bash_events/{bash_command_id}` and the matching
   * `BashOutput` events. Null when the run failed before a command was
   * dispatched (e.g. sandbox provisioning errors).
   */
  bash_command_id: string | null;
  /**
   * ID of the cloud sandbox that hosted the run. Script (deterministic)
   * automations never create a conversation, so on cloud backends this is
   * the only handle to the agent-server holding their logs. Null when the
   * run failed before a sandbox was provisioned; absent entirely against an
   * automation service that predates the field.
   */
  sandbox_id?: string | null;
  error_detail: string | null;
  status_detail?: AutomationRunStatusDetail | null;
  run_metadata?: AutomationRunMetadata | null;
  /**
   * Accumulated LLM cost of the run in USD, reported by the SDK in the
   * completion callback. `null` means unknown — the run predates cost
   * tracking, or ended without a callback (cancelled, watchdog timeout).
   * Absent entirely when the automation service is older than the release
   * that added the field, hence optional.
   */
  cost?: number | null;
  /**
   * User-facing live phase from automation ≥1.9.0. Free-form text the
   * service already sanitised for the dashboard — not a translation key.
   * `null` means nothing has been reported; absent entirely against a
   * service older than phase reporting.
   */
  current_phase?: string | null;
  created_at?: string;
  started_at: string;
  completed_at: string | null;
}

export interface AutomationRunsResponse {
  runs: AutomationRun[];
  total: number;
  /**
   * Lifetime run counts by status, unaffected by pagination. Sparse — a
   * status with no runs has no key, so when the field is present a missing
   * key means zero. Absent entirely when the automation service is older
   * than the release that added it.
   */
  status_counts?: Partial<Record<AutomationRunStatus, number>>;
}

export type ActivityLogExportFormat = "json" | "csv";

/** Client-built Activity Log export row (from list runs + automation detail). */
export interface AutomationRunExportRow {
  run_id: string;
  automation_id: string;
  automation_name: string;
  trigger: AutomationTrigger | Record<string, unknown>;
  start_time: string | null;
  end_time: string | null;
  duration_seconds: number | null;
  status: AutomationRunStatus;
  conversation_id: string | null;
  conversation_url: string | null;
  error: string | null;
  /**
   * Accumulated LLM cost in USD, or null when unknown. Unlike
   * `AutomationRun["cost"]` this is always present: the row normalizes a
   * missing field to null so every exported record has the same shape.
   */
  cost: number | null;
  /**
   * The run's `current_phase` as stored. Null only when the run has no phase.
   */
  phase: string | null;
}

/** One side of a ratio query. */
export interface FactoryInstalledMetricCardOperand {
  key: string;
  stream_name?: string | null;
  operation: string;
}

/** A named group of automations (`GET /v1/factories`). */
export interface FactoryInstalledMetricCard {
  id: string;
  type: "metric" | "table" | string;
  title: string;
  description?: string | null;
  query?: {
    key?: string | null;
    stream_name?: string | null;
    operation?: string | null;
    headline_key?: string | null;
    /** A ratio query has these two in place of `key` and `stream_name`. */
    numerator?: FactoryInstalledMetricCardOperand | null;
    denominator?: FactoryInstalledMetricCardOperand | null;
  } | null;
  display?: {
    format?: string | null;
    unit?: string | null;
    precision?: number | null;
    currency?: string | null;
  } | null;
  sizes?: string[] | null;
  default_view?: {
    size?: string | null;
    chart?: string | null;
    window?: string | null;
    group_by?: string | null;
    headline?: string | null;
    max_rows?: number | null;
  } | null;
}

/** A named group of automations (`GET /v1/factories`). */
export interface Factory {
  id: string;
  name: string;
  /** Markdown from the factory plugin's FACTORY.md; absent on older services. */
  description?: string | null;
  /** Ordered installed metric card declarations; absent on older services. */
  metric_cards?: FactoryInstalledMetricCard[] | null;
  /** Outcome key registry; used to infer basic card capabilities. */
  outcome_keys?: Record<
    string,
    {
      type?: string | null;
      kind?: string | null;
      semantics?: string | null;
      grain?: string | null;
      shape?: string | null;
      columns?: import("#/types/factory-cards").TableColumn[] | null;
    }
  > | null;
  /** Live (not soft-deleted) automations in the factory. */
  automation_count: number;
  created_at: string;
  updated_at: string;
}

export interface FactoryListResponse {
  factories: Factory[];
  total: number;
}

/** One card on a factory page, as the automation service saves it. */
export interface FactoryPagePlacement {
  card_id: string;
  /** Tells two placements of one card apart. Absent: the placement is known by its `card_id`. */
  placement_id?: string | null;
  /** A declared view's fields, plus a title and footer on services that save them. */
  view?:
    | (NonNullable<FactoryInstalledMetricCard["default_view"]> & {
        title?: string | null;
        footer?: MetricFooter | null;
      })
    | null;
}

/**
 * The saved options of one placement: every field of a placement's `view`
 * except `size`. In a change, `null` clears a field and a field left out is
 * not touched.
 */
export interface FactoryCardOptions {
  title?: string | null;
  footer?: MetricFooter | null;
  chart?: string | null;
  window?: string | null;
  group_by?: string | null;
  headline?: string | null;
  per?: string | null;
  rate_of?: string | null;
  compare?: string | null;
  max_rows?: number | null;
}

/** One placement's saved options (`.../pages/default/card-options`). */
export interface FactoryCardOptionsEntry {
  placement_id: string;
  card_id: string;
  options: FactoryCardOptions;
}

/** Only placements that have options and are still on the layout. */
export interface FactoryCardOptionsList {
  options: FactoryCardOptionsEntry[];
}

/** A factory page (`GET /v1/factories/{id}/pages/default`). */
export interface FactoryPage {
  id: string;
  name: string;
  /** Null until someone arranges the page; an empty list is a page with no cards. */
  cards: FactoryPagePlacement[] | null;
  /** Sent back with a save, so that a save over someone else's change is refused. */
  version: number;
}

/** One page of an automation's key-value store keys. */
export interface AutomationKvKeysResponse {
  keys: string[];
  count: number;
  total: number;
  limit: number;
  offset: number;
}

/** A key of an automation's key-value store with its decoded JSON value. */
export interface AutomationKvEntry {
  key: string;
  value: unknown;
  version: number;
  created_at: string;
  updated_at: string;
}

/** The result of an atomic batch write to an automation's key-value store. */
export interface AutomationKvBatchResponse {
  version: number;
  results: Array<Record<string, unknown>>;
}
