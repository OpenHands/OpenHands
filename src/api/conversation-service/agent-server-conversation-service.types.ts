import type { ConversationInfo } from "@openhands/typescript-client";
import { ConversationTrigger } from "../open-hands.types";
import type { ClientToolSpec } from "../canvas-ui-client-tool";
import { Provider } from "#/types/settings";
import { SuggestedTask } from "#/utils/types";
import { ExecutionStatus } from "#/types/agent-server/core";
import type {
  ACPEffortChoice,
  ACPModelOption,
} from "#/constants/acp-providers";

export type LlmReasoningEffort = "none" | "low" | "medium" | "high" | "xhigh";

/**
 * Lifecycle state of a cloud sandbox. Mirrors OpenHands' V1SandboxStatus.
 * Local agent-server conversations do not carry this field (null).
 */
export type SandboxStatus =
  "PAUSED" | "RUNNING" | "STARTING" | "MISSING" | "ERROR";

// Plugin specification for starting conversations with plugins
export interface PluginSpec {
  source: string; // Plugin source: 'github:owner/repo', git URL, or local path
  ref?: string | null; // Optional branch, tag, or commit
  repo_path?: string | null; // Subdirectory path within the git repository
  parameters?: Record<string, unknown> | null; // User-provided configuration values
  // Client-side display label (e.g. an installed plugin's `name`). Not a
  // coordinate and not required by the agent-server; used only for rendering.
  name?: string | null;
}

// V1 Metrics Types
export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  context_window: number;
  per_turn_token: number;
}

export interface MetricsSnapshot {
  accumulated_cost: number | null;
  max_budget_per_task: number | null;
  accumulated_token_usage: TokenUsage | null;
  usage_breakdown?: UsageBreakdownEntry[] | null;
}

// V1 API Types for requests
// These types match the SDK's TextContent and ImageContent formats
export interface MessageTextContent {
  type: "text";
  text: string;
}

export interface MessageImageContent {
  type: "image";
  image_urls: string[];
}

export type MessageContent = MessageTextContent | MessageImageContent;

type MessageRole = "user" | "system" | "assistant" | "tool";

export interface SendMessageRequest {
  role: MessageRole;
  content: MessageContent[];
}

export interface ConversationTitleGeneration {
  status: "pending" | "generated" | "fallback";
  title: string;
  deadline_at: string;
}

/**
 * Where a conversation started from an existing one keeps its files: a
 * folder of its own in that conversation's sandbox, or that conversation's
 * folder.
 */
export type SandboxWorkspace = "new" | "same";

export interface AppConversationStartRequest {
  generate_title_on_submit?: boolean;
  // Re-provision an EXISTING conversation (waking a recycled sandbox) instead
  // of minting a new one. The backend keys the rebuilt conversation on this id
  // and, for ACP, resumes it from the durable event store with a bootstrap
  // prompt (OpenHands#14640). Omit/null to create a fresh conversation.
  conversation_id?: string | null;
  initial_message?: SendMessageRequest | null;
  // Appended to the started agent's system message by the app-server.
  system_message_suffix?: string | null;
  processors?: unknown[]; // EventCallbackProcessor - keeping as unknown for now
  llm_model?: string | null;
  // One-off launch on a saved LLM profile (by name), without activating it.
  llm_profile?: string | null;
  selected_repository?: string | null;
  selected_branch?: string | null;
  git_provider?: Provider | null;
  /** Cloud only: the connected git provider to clone with; omit for the type's default. */
  git_provider_id?: number;
  suggested_task?: SuggestedTask | null;
  title?: string | null;
  trigger?: ConversationTrigger | null;
  pr_number?: number[];
  parent_conversation_id?: string | null;
  agent_type?: "default" | "plan";
  sandbox_id?: string | null;
  // Cloud only: start a top-level conversation from this existing one, in its
  // sandbox and with its repositories. `sandbox_workspace` is sent with it.
  source_conversation_id?: string;
  sandbox_workspace?: SandboxWorkspace;
  plugins?: PluginSpec[] | null; // Plugins to load when starting the conversation
  client_tools?: ClientToolSpec[] | null; // Browser/client-handled tools registered with the runtime
  tags?: Record<string, string> | null; // Conversation tags to persist at start
  // The domain flavor to start the conversation in (Cloud only). The server
  // refuses one that is not turned on for the user.
  flavor?: string | null;
  // One-off launch from a saved AgentProfile, resolved server-side (#3727).
  // Accepted by the cloud app-server (OpenHands #15060) on
  // POST /api/v1/app-conversations; the local path uses the encrypted
  // agent_settings builder instead, which threads its own agentProfileId.
  agent_profile_id?: string | null;
  /**
   * Deployment context applied after agent resolution. The cloud app-server
   * forwards `system_message_suffix_append` to the resolved agent's
   * system-message suffix, mirroring the SDK's `AgentLaunchAdditions`. Used
   * here to route the first message through the Model Router when the user
   * enables "Run at conversation start".
   */
  agent_launch_additions?: {
    system_message_suffix_append?: string | null;
    selected_reasoning_effort?: LlmReasoningEffort | null;
  } | null;
  // Opt-in Enterprise GitLab relay (broker) launch mode. Only sent when the
  // user explicitly opted in from the home launcher; omitted otherwise so
  // older servers receive the unchanged payload. The connection rides
  // the existing `git_provider_id` field above.
  gitlab_broker?: GitLabBrokerRequest | null;
  // Cyber only, and only from its own screens: the verified domain a security
  // test is for, or the finding an agent is to fix. The server checks both.
  cyber_domain_id?: string;
  cyber_fix_finding_id?: string;
}

/** Access level requested for a GitLab relay (broker) launch. */
export type GitLabBrokerAccess = "read" | "read_write";

/** Wire shape of `AppConversationStartRequest.gitlab_broker`. */
export interface GitLabBrokerRequest {
  project: string;
  access: GitLabBrokerAccess;
}

/** Response of `GET /api/v1/gitlab-relay/availability` (Enterprise). */
export interface GitLabRelayAvailability {
  available: boolean;
  git_provider_id?: number | null;
}

/**
 * Client-side GitLab relay selection carried from the home launcher to the
 * cloud start request. `gitProviderId` is the value the availability probe
 * returned (forwarded only when non-null).
 */
export interface GitLabBrokerSelection {
  project: string;
  access: GitLabBrokerAccess;
  gitProviderId?: number | null;
}

export type AppConversationStartTaskStatus =
  | "WORKING"
  | "WAITING_FOR_SANDBOX"
  | "PREPARING_REPOSITORY"
  | "RUNNING_SETUP_SCRIPT"
  | "SETTING_UP_GIT_HOOKS"
  | "SETTING_UP_SKILLS"
  | "STARTING_CONVERSATION"
  | "READY"
  | "ERROR";

export interface AppConversationStartTask {
  title_generation?: ConversationTitleGeneration | null;
  id: string;
  created_by_user_id: string | null;
  status: AppConversationStartTaskStatus;
  detail: string | null;
  app_conversation_id: string | null;
  /**
   * Whether the sandbox this task started came from a warm pool rather than
   * being newly created. Null or absent when the task reused a sandbox or the
   * backend does not report it.
   */
  sandbox_from_warm_pool?: boolean | null;
  /**
   * True when the task asked for a workspace in a running sandbox and started
   * a new sandbox because none could be reused; false when it joined one.
   * Null or absent when the task did not ask, or the backend does not report it.
   */
  sandbox_reuse_fallback?: boolean | null;
  agent_server_url: string | null;
  request: AppConversationStartRequest;
  created_at: string;
  updated_at: string;
}

export interface SendMessageResponse {
  role: "user" | "system" | "assistant" | "tool";
  content: MessageContent[];
}

export interface ConversationWorkspace {
  working_dir: string | null;
}

export interface LaunchedAgentProfile {
  agent_profile_id: string;
  revision: number;
  /** The secrets the conversation may use; null is every saved secret. */
  secret_refs?: string[] | null;
}

export interface AppConversation {
  title_generation?: ConversationTitleGeneration | null;
  broken_reason?: "metadata" | "state";
  id: string;
  created_by_user_id: string | null;
  selected_repository: string | null;
  selected_branch: string | null;
  git_provider: Provider | null;
  git_provider_id?: number | null;
  title: string | null;
  trigger: ConversationTrigger | null;
  pr_number: number[];
  /**
   * High-level kind of the conversation's agent — ``"openhands"`` for an LLM-
   * driven Agent, ``"acp"`` for an ACPAgent that delegates to an external
   * ACP CLI subprocess. Consumers can use this to gate UI affordances that
   * only make sense for one kind (e.g. the LLM-profile switcher in the chat
   * header is a no-op for ACP conversations even though ``llm_model`` may
   * carry the ACP subprocess model for display).
   */
  agent_kind?: "openhands" | "acp" | null;
  /**
   * The domain flavor the conversation belongs to (Cloud only), set by the
   * server when it started and never changed. Absent or null for an ordinary
   * conversation.
   */
  flavor?: string | null;
  launched_agent_profile?: LaunchedAgentProfile | null;
  /**
   * For ACP conversations, the registry key of the ACP CLI server the
   * conversation was launched against (e.g. ``"claude-code"``, ``"codex"``,
   * ``"gemini-cli"``). Populated from ``info.tags.acpserver`` — see
   * ``ACP_SERVER_TAG_KEY`` in ``agent-server-adapter.ts`` for the wire
   * format and the rationale behind the snake_case-incompatible
   * ``acpserver`` form. ``null`` for OpenHands conversations and for ACP
   * conversations whose tag wasn't stamped (e.g. created via an older
   * client or via the raw API). Consumers resolve the display name via
   * ``getAcpProviderDisplayName(acp_server)`` and fall back to a generic
   * "ACP" chip when the key is unknown or null.
   */
  acp_server?: string | null;
  /**
   * Models the conversation's ACP session offers, as its server reported them.
   * Empty before the session starts and on servers that don't report models.
   */
  acp_available_models?: ACPModelOption[] | null;
  /** Reasoning effort the ACP session reports for its current model. */
  acp_current_effort?: string | null;
  /** Effort levels the ACP session offers for its current model. */
  acp_available_efforts?: ACPEffortChoice[] | null;
  /** Reasoning effort the native OpenHands LLM reports for its current model. */
  llm_current_effort?: ConversationInfo["current_effort"];
  /** Effort levels the native OpenHands LLM offers for its current model. */
  llm_available_efforts?: ACPEffortChoice[] | null;
  /**
   * Server-side key-value tags from the agent-server's
   * ``ConversationInfo.tags`` (settable at creation and via
   * ``PATCH /api/conversations/{id}``). Automations and API clients use these
   * for attribution (e.g. ``origin=slack``, ``owner=alice``). Includes
   * reserved/internal keys such as ``acpserver`` — display consumers should
   * go through ``getDisplayConversationTags`` in ``agent-server-adapter.ts``
   * rather than reading this raw. Cloud conversations carry tags too, from
   * the app-server's app-conversation. ``null``/absent for agent-servers
   * that don't return tags. The sidebar's pin/archive state rides this map
   * (see `conversation-tag-flags.ts`).
   *
   * PATCH semantics differ by backend: the agent-server replaces the
   * **complete** ``tags`` map on every PATCH — it does not merge individual
   * keys, so a writer adding one tag must read the current map, merge, and
   * send the full desired result, or it will silently drop every other tag
   * (including ``acpserver``). The Cloud app-server instead applies a merge
   * patch (a `null` value deletes a key) and rejects server-managed keys.
   */
  tags?: Record<string, string> | null;
  llm_model: string | null;
  metrics: MetricsSnapshot | null;
  created_at: string;
  updated_at: string;
  execution_status: ExecutionStatus | null;
  /**
   * Cloud-only sandbox lifecycle status. Mirrors OpenHands' V1SandboxStatus.
   * Absent / null for local agent-server conversations.
   */
  sandbox_status?: SandboxStatus | null;
  conversation_url: string | null;
  session_api_key: string | null;
  sandbox_id: string | null;
  workspace?: ConversationWorkspace | null;
  /**
   * The local workspace the user explicitly attached when creating this
   * conversation. Client-side only — never round-tripped to the agent-server
   * or cloud. Null/undefined for conversations created via "No workspace".
   * Distinct from `workspace.working_dir`, which is the runtime path and may
   * either match this folder directly or point at a per-conversation worktree.
   */
  selected_workspace?: string | null;
  /**
   * The LLM profile this conversation was created with / last switched to.
   * Hydrated from client-side metadata (see
   * `ConversationMetadata.active_profile`). Preferred over matching
   * `llm_model` against the profile list, which is ambiguous when several
   * profiles share a model (#1082). Null when unknown (e.g. created by an
   * older client) — consumers fall back to model-matching.
   */
  active_profile?: string | null;
  public?: boolean;
  sub_conversation_ids: string[];
  /**
   * Server-owned link to the conversation this one was launched from
   * (agent-server >= 1.37.1, SDK #4188). ``null``/absent for top-level
   * conversations and on backends that omit the field (Cloud excludes child
   * conversations from the list server-side).
   */
  parent_conversation_id?: string | null;
}

export interface AppConversationPage {
  items: AppConversation[];
  next_page_id: string | null;
}

export interface Skill {
  name: string;
  type: "repo" | "knowledge" | "agentskills";
  content: string;
  triggers: string[];
  source?: string | null;
  description?: string | null;
  version?: string;
  license?: string | null;
  compatibility?: string | null;
  metadata?: Record<string, string> | null;
  allowed_tools?: string[] | null;
  is_agentskills_format?: boolean;
  disable_model_invocation?: boolean;
}

export interface HookDefinition {
  type: string; // 'command', 'prompt' or 'agent'
  command: string; // Empty for prompt and agent hooks
  prompt?: string; // Text of a prompt hook; the server sends null when absent
  system_prompt?: string; // Text of an agent hook; the server sends null when absent
  timeout?: number; // Omitted when a server leaves the SDK default implicit
  async?: boolean;
}

export interface HookMatcher {
  matcher: string; // Pattern: '*', exact match, or regex
  hooks?: HookDefinition[]; // May be undefined while hooks are still executing on the server
}

export interface HookEvent {
  event_type: string; // e.g., 'stop', 'pre_tool_use', 'post_tool_use'
  matchers: HookMatcher[];
}

export interface GetHooksResponse {
  hooks: HookEvent[];
}

// Runtime conversation types (from agent server)
export interface RuntimeConversationStats {
  usage_to_metrics: Record<string, RuntimeMetrics>;
}

/** Cost and tokens of one model, summed over the usage ids that used it. */
export interface UsageBreakdownEntry {
  modelName: string;
  accumulatedCost: number;
  usage: Pick<
    TokenUsage,
    | "prompt_tokens"
    | "completion_tokens"
    | "cache_read_tokens"
    | "cache_write_tokens"
  >;
}

export interface RuntimeMetrics {
  model_name: string;
  accumulated_cost: number;
  max_budget_per_task: number | null;
  accumulated_token_usage: TokenUsage | null;
  costs: Cost[];
  response_latencies: ResponseLatency[];
  token_usages: TokenUsage[];
}

export interface Cost {
  model: string;
  cost: number;
  timestamp: number;
}

export interface ResponseLatency {
  model: string;
  latency: number;
  response_id: string;
}

export interface RuntimeConversationInfo {
  id: string;
  max_budget_per_run?: number | null;
  title: string | null;
  metrics: MetricsSnapshot | null;
  created_at: string;
  updated_at: string;
  status: ExecutionStatus;
  stats: RuntimeConversationStats;
  /** Models an ACP session reported; empty otherwise. */
  available_models: ACPModelOption[];
  /** Reasoning effort an ACP session reports for its current model. */
  current_effort?: string | null;
  /** Effort levels an ACP session offers for its current model. */
  available_efforts?: ACPEffortChoice[];
}
