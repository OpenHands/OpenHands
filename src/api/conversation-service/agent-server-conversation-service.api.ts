import {
  type ACPEffortOption,
  type ACPModelInfo,
  ConversationSortOrder,
  type ForkConversationRequest,
  type LLMConfig,
  type MCPConfig,
  type ModelRouterStatus,
  type VSCodeStatusResponse,
} from "@openhands/typescript-client";
import {
  ConversationClient,
  FileClient,
  ProfilesClient,
  VSCodeClient,
} from "@openhands/typescript-client/clients";
import { randomUUID } from "#/utils/random-uuid";
import { getEditorToken } from "#/utils/vscode-url-helper";
import { isOpenHandsProviderModel } from "#/utils/format-model-name";
import { AgentKind, Provider } from "#/types/settings";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { getAgentServerWorkingDir } from "../agent-server-config";
import {
  resolveConversationHooksProjectDir,
  resolveNewConversationWorkspace,
} from "../conversation-workspace";
import HooksService from "../hooks-service";
import type { Backend } from "../backend-registry/types";
import {
  getActiveBackend,
  getEffectiveLocalBackend,
} from "../backend-registry/active-store";
import { callCloudProxy } from "../cloud/proxy";
import { activeOrgForBackend } from "../cloud/client";
import ProfilesService, {
  type ProfileDetailResponse,
  type ProfileListResponse,
  type ProfileMutationResponse,
  type SaveProfileRequest,
} from "../profiles-service/profiles-service.api";
import {
  batchGetCloudConversations,
  createCloudAppConversation,
  deleteCloudConversation,
  downloadCloudConversation,
  getCloudAppConversationStartTask,
  readCloudConversationFile,
  searchCloudConversations,
  updateCloudConversationPublicFlag,
  updateCloudConversationRepository,
  updateCloudConversationTags,
  updateCloudConversationTitle,
} from "../cloud/conversation-service.api";
import {
  conversationTagFlagPatch,
  withConversationTagFlags,
} from "#/utils/conversation-tag-flags";
import {
  DirectConversationInfo,
  GIT_PROVIDER_TAG_KEY,
  REPOSITORY_TAG_KEY,
  SELECTED_BRANCH_TAG_KEY,
  buildRouterAtStartSystemSuffix,
  buildStartConversationRequestWithEncryptedSettings,
  buildStartPlanningConversationRequestWithEncryptedSettings,
  buildWorkspaceTags,
  emptyHooksResponse,
  fetchBackendExecutionRuntime,
  getDefaultConversationTitle,
  toAppConversation,
  toConversationPage,
  toHooksResponse,
} from "../agent-server-adapter";
import { GetVSCodeUrlResponse } from "../open-hands.types";
import {
  getAgentServerClientOptions,
  NoBackendAvailableError,
} from "../agent-server-client-options";
import { isSdkHttpStatusError } from "../agent-server-compatibility";
import { getApiErrorBody } from "#/utils/api-error-message";
import SettingsService from "../settings-service/settings-service.api";
import { getTelemetryDistinctId } from "../../services/telemetry";
import {
  ConversationMetadata,
  getStoredConversationMetadata,
  mergeStoredConversationMetadata,
  removeStoredConversationMetadata,
  setStoredConversationMetadata,
  type WorkspaceMode,
} from "../conversation-metadata-store";
import { resolveTitleLlmProfile } from "#/utils/title-llm-profile";
import {
  toAcpEffortChoices,
  toAcpModelOptions,
} from "#/constants/acp-providers";
import {
  isPlannerConversationOf,
  LOCAL_PLANNER_PARENT_TAG_KEY,
} from "#/utils/plan-file";
import { buildAutomationSetupModeTags } from "#/utils/automation-draft-tags";
import {
  AUTOMATION_SETUP_SYSTEM_SUFFIX,
  buildAutomationFormUpdateClientTool,
} from "../automation-form-client-tool";
import type { DeploymentCapabilities } from "#/manifests/types";
import { CANVAS_UI_CLIENT_TOOL } from "../canvas-ui-client-tool";
import { LAUNCH_CHILD_CONVERSATION_CLIENT_TOOL } from "../launch-child-conversation-client-tool";
import type {
  GetHooksResponse,
  PluginSpec,
  AppConversation,
  AppConversationPage,
  AppConversationStartRequest,
  AppConversationStartTask,
  GitLabBrokerSelection,
  MetricsSnapshot,
  RuntimeConversationInfo,
  RuntimeConversationStats,
  SandboxWorkspace,
  SendMessageRequest,
  SendMessageResponse,
} from "./agent-server-conversation-service.types";

const DEFAULT_CONVERSATION_TIMESTAMP = "1970-01-01T00:00:00.000Z";

/** Captured synchronously before a delete mutation's asynchronous callbacks. */
export type ConversationDeletionScope =
  | {
      kind: "local";
      client: ConversationClient;
      backend: Backend;
      orgId: string | null;
    }
  | {
      kind: "cloud";
      backend: Backend;
      orgId: string | null;
    };
// Creating the first conversation right after a cold agent-server boot (fresh
// machine or the packaged desktop app, where uvx may still be warming caches)
// can exceed the client's 60s default timeout.
const CREATE_CONVERSATION_TIMEOUT_MS = 5 * 60 * 1000;
// The agent-server rejects the whole create request when any tag value is
// longer than this (SDK `TAG_VALUE_MAX_LENGTH`).
const TAG_VALUE_MAX_LENGTH = 256;
const INVALID_CONVERSATION_RESPONSE_MESSAGE =
  "Unable to load conversations because the selected agent server returned " +
  "data this UI does not understand. Check the backend URL/session key and " +
  "update the agent server if needed.";
const CONVERSATION_SANDBOX_STARTING_MESSAGE =
  "Conversation sandbox is still starting. Wait for it to finish, then try again.";

type ClientAheadReasoningEffortBody = {
  effort?: string | null;
};

type ClientAheadHttpClient = {
  post: <T>(
    url: string,
    body: ClientAheadReasoningEffortBody,
  ) => Promise<{ data: T }>;
};

type ClientAheadConversationClient = {
  switchReasoningEffort?: (id: string, effort: string | null) => Promise<void>;
  client?: ClientAheadHttpClient;
};

type ReasoningEffortSwitchResult = "switched" | "fallback";

async function switchReasoningEffortWithClientAheadApi(
  conversationClient: ConversationClient,
  conversationId: string,
  effort: string | null,
): Promise<ReasoningEffortSwitchResult> {
  const clientAhead =
    conversationClient as unknown as ClientAheadConversationClient;
  const nativeSwitch = clientAhead.switchReasoningEffort;
  if (typeof nativeSwitch === "function") {
    try {
      await nativeSwitch.call(conversationClient, conversationId, effort);
      return "switched";
    } catch (error) {
      if (
        isSdkHttpStatusError(error, 404) ||
        isSdkHttpStatusError(error, 405)
      ) {
        return "fallback";
      }
      throw error;
    }
  }

  if (!clientAhead.client) return "fallback";

  try {
    await clientAhead.client.post(
      `/api/conversations/${conversationId}/switch_reasoning_effort`,
      { effort },
    );
    return "switched";
  } catch (error) {
    if (isSdkHttpStatusError(error, 404) || isSdkHttpStatusError(error, 405)) {
      return "fallback";
    }
    throw error;
  }
}

function invalidConversationResponse(): Error {
  return new Error(INVALID_CONVERSATION_RESPONSE_MESSAGE);
}

async function resolveCloudConversationRuntime(
  conversationId: string,
  runtime?: ConversationRuntimeContext | null,
): Promise<
  ConversationRuntimeContext & {
    conversationUrl: string;
    sessionApiKey: string;
  }
> {
  let conversationUrl = runtime?.conversationUrl?.trim() ?? null;
  let sessionApiKey = runtime?.sessionApiKey?.trim() ?? null;

  if (!conversationUrl || !sessionApiKey) {
    const [conversation] = await batchGetCloudConversations([conversationId]);
    conversationUrl = conversation?.conversation_url?.trim() ?? null;
    sessionApiKey = conversation?.session_api_key?.trim() ?? null;
  }

  if (!conversationUrl || !sessionApiKey) {
    throw new Error(CONVERSATION_SANDBOX_STARTING_MESSAGE);
  }

  return { conversationUrl, sessionApiKey };
}

async function getConversationRuntimeClient(
  conversationId: string,
  runtime?: ConversationRuntimeContext | null,
): Promise<ConversationClient> {
  if (getActiveBackend().backend.kind !== "cloud") {
    return new ConversationClient(getAgentServerClientOptions());
  }

  const cloudRuntime = await resolveCloudConversationRuntime(
    conversationId,
    runtime,
  );
  return new ConversationClient(
    getAgentServerClientOptions({ conversationId, ...cloudRuntime }),
  );
}

async function getConversationProfilesClient(
  conversationId: string,
  runtime?: ConversationRuntimeContext | null,
): Promise<ProfilesClient> {
  if (getActiveBackend().backend.kind !== "cloud") {
    return new ProfilesClient(getAgentServerClientOptions());
  }

  const cloudRuntime = await resolveCloudConversationRuntime(
    conversationId,
    runtime,
  );
  return new ProfilesClient(
    getAgentServerClientOptions({ conversationId, ...cloudRuntime }),
  );
}

function nonBlankString(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

async function addRuntimeOpenHandsCredentialIfNeeded(
  profilesClient: ProfilesClient,
  profileName: string,
  request: SaveProfileRequest,
): Promise<SaveProfileRequest> {
  if (getActiveBackend().backend.kind !== "cloud") return request;
  const llm = isRecord(request.llm) ? request.llm : null;
  const model = nonBlankString(llm?.model);
  if (!llm || !isOpenHandsProviderModel(model)) return request;
  if (nonBlankString(llm.api_key)) return request;

  let profileNames: string[] = [];
  try {
    const profiles = await profilesClient.listProfiles();
    profileNames = [
      profiles.active_profile,
      ...profiles.profiles
        .filter((profile) => profile.name !== profileName)
        .map((profile) => profile.name),
    ].filter((name): name is string => Boolean(name));
  } catch {
    return request;
  }

  for (const sourceName of [...new Set(profileNames)]) {
    try {
      const source = await profilesClient.getProfile(sourceName, {
        exposeSecrets: "encrypted",
      });
      const config = isRecord(source.config) ? source.config : {};
      if (!isOpenHandsProviderModel(nonBlankString(config.model))) continue;
      const apiKey = nonBlankString(config.api_key);
      if (!apiKey) continue;

      const nextLlm = { ...llm, api_key: apiKey };
      const baseUrl = nonBlankString(config.base_url);
      if (baseUrl && !nonBlankString(nextLlm.base_url)) {
        nextLlm.base_url = baseUrl;
      }
      return { ...request, llm: nextLlm as SaveProfileRequest["llm"] };
    } catch {
      // Try the next profile; a dangling active_profile should not block save.
    }
  }

  return request;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" ? value : null;
}

function numberOrZero(value: unknown): number {
  return typeof value === "number" ? value : 0;
}

function stringOrNull(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function normalizeAcpEfforts(value: unknown): ACPEffortOption[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry) =>
    isRecord(entry) && typeof entry.value === "string"
      ? [{ value: entry.value, name: stringOrNull(entry.name) }]
      : [],
  );
}

function normalizeAcpModels(value: unknown): ACPModelInfo[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((entry) => {
    if (!isRecord(entry) || typeof entry.model_id !== "string") return [];
    return [
      {
        model_id: entry.model_id,
        name: stringOrNull(entry.name),
        description: stringOrNull(entry.description),
      },
    ];
  });
}

function readTimestamp(
  item: Record<string, unknown>,
  snakeKey: "created_at" | "updated_at",
  camelKey: "createdAt" | "updatedAt",
): string {
  const value = item[snakeKey] ?? item[camelKey];
  return typeof value === "string" && value.trim()
    ? value
    : DEFAULT_CONVERSATION_TIMESTAMP;
}

function normalizeTokenUsage(
  value: unknown,
): NonNullable<MetricsSnapshot["accumulated_token_usage"]> | null {
  if (!isRecord(value)) return null;

  return {
    prompt_tokens: numberOrZero(value.prompt_tokens),
    completion_tokens: numberOrZero(value.completion_tokens),
    cache_read_tokens: numberOrZero(value.cache_read_tokens),
    cache_write_tokens: numberOrZero(value.cache_write_tokens),
    context_window: numberOrZero(value.context_window),
    per_turn_token: numberOrZero(value.per_turn_token),
  };
}

function normalizeMetrics(value: unknown): MetricsSnapshot | null {
  if (!isRecord(value)) return null;

  return {
    accumulated_cost: numberOrNull(value.accumulated_cost),
    max_budget_per_task: numberOrNull(value.max_budget_per_task),
    accumulated_token_usage: normalizeTokenUsage(value.accumulated_token_usage),
  };
}

// Shallow check only (matches the trust level `getRuntimeConversation` used
// before this field was threaded through `DirectConversationInfo`): the
// per-usage-id entries are consumed via `combineUsageMetrics`, which already
// tolerates missing/malformed fields, so there's no need to validate them here.
function normalizeStats(value: unknown): RuntimeConversationStats | null {
  return isRecord(value)
    ? (value as unknown as RuntimeConversationStats)
    : null;
}

function normalizeRuntimeInfo(
  value: unknown,
): DirectConversationInfo["runtime_info"] {
  if (!isRecord(value)) return null;
  const runtimeStatus = value.runtime_status;
  if (
    runtimeStatus !== "available" &&
    runtimeStatus !== "starting" &&
    runtimeStatus !== "missing" &&
    runtimeStatus !== "ownership_lost" &&
    runtimeStatus !== "error"
  ) {
    return null;
  }

  return {
    runtime_status: runtimeStatus,
    can_resume: value.can_resume === true,
  };
}

function normalizeAgent(value: unknown): DirectConversationInfo["agent"] {
  if (!isRecord(value)) return null;
  const llm = isRecord(value.llm)
    ? { model: stringOrNull(value.llm.model) }
    : null;
  // ``kind`` is the SDK's pydantic discriminator (``"Agent"`` vs ``"ACPAgent"``);
  // ``toAppConversation`` reads it to derive ``agent_kind``. ``acp_server`` is
  // the ACP provider identity (``ACPAgent.acp_server``, SDK #3692) — required so
  // the adapter can source the chip + in-conversation model list from the agent
  // when the ``acpserver`` tag is absent (a profile launch doesn't stamp it,
  // #1571). ``acp_model`` is the Canvas-configured model — preserved so the chip
  // can fall back to it when the SDK runtime model fields aren't populated.
  // Preserving these makes the wire path agree with the unit-test path that
  // builds ``DirectConversationInfo`` directly
  // (e.g. ``__tests__/api/agent-server-adapter.test.ts``).
  return {
    kind: stringOrNull(value.kind),
    acp_server: stringOrNull(value.acp_server),
    acp_model: stringOrNull(value.acp_model),
    llm,
  };
}

function normalizeWorkspace(
  value: unknown,
): DirectConversationInfo["workspace"] {
  if (!isRecord(value)) return null;
  return { working_dir: stringOrNull(value.working_dir) };
}

/**
 * Accept the agent-server's ``tags: Record[str, str]`` payload defensively:
 * the wire shape is guaranteed by the server-side validator (keys
 * ``^[a-z0-9]+$``, string values), but a non-conforming response (older
 * server, raw API write, future schema drift) must never crash the parser
 * — Canvas only consumes ``acpserver`` and falls back to a generic chip
 * for anything it doesn't recognize. Drop entries whose value isn't a
 * plain string; return ``null`` when the wire field is absent or not an
 * object so consumers can use ``info.tags?.[KEY] ?? null`` uniformly.
 */
function normalizeTags(value: unknown): Record<string, string> | null {
  if (!isRecord(value)) return null;
  const tags: Record<string, string> = {};
  for (const [key, entry] of Object.entries(value)) {
    if (typeof entry === "string") {
      tags[key] = entry;
    }
  }
  return tags;
}

/**
 * ``ConversationInfo.sub_conversation_ids`` — the agent-server derives it from
 * its own catalog of conversations that name this one as parent (SDK #4188),
 * which is what lets Canvas find a conversation's local planner without any
 * browser-local state. Absent on agent-servers older than 1.37.1; parsed
 * defensively so a non-conforming payload degrades to "no children" instead of
 * crashing the list.
 */
function normalizeSubConversationIds(value: unknown): string[] | null {
  if (!Array.isArray(value)) return null;
  return value.filter((entry): entry is string => typeof entry === "string");
}

function normalizeLaunchedAgentProfile(
  value: unknown,
): DirectConversationInfo["launched_agent_profile"] {
  if (!isRecord(value)) return null;
  const {
    agent_profile_id: agentProfileId,
    revision,
    secret_refs: secretRefs,
  } = value;
  if (typeof agentProfileId !== "string" || typeof revision !== "number") {
    return null;
  }
  return {
    agent_profile_id: agentProfileId,
    revision,
    secret_refs: Array.isArray(secretRefs)
      ? secretRefs.filter((name): name is string => typeof name === "string")
      : null,
  };
}

function normalizeAbsolutePath(path: string): string | null {
  const normalizedPath = path.replace(/\\/g, "/");

  let root: string;
  let remainder: string;

  if (/^[A-Za-z]:\//.test(normalizedPath)) {
    root = normalizedPath.slice(0, 3);
    remainder = normalizedPath.slice(3);
  } else if (normalizedPath.startsWith("/")) {
    root = "/";
    remainder = normalizedPath.slice(1);
  } else {
    return null;
  }

  const segments: string[] = [];
  for (const segment of remainder.split("/")) {
    if (segment && segment !== ".") {
      if (segment === "..") {
        if (!segments.length) return null;
        segments.pop();
      } else {
        segments.push(segment);
      }
    }
  }

  return `${root}${segments.join("/")}`;
}

function requirePathInsideDirectory(path: string, directory: string): string {
  const normalizedPath = normalizeAbsolutePath(path);
  const normalizedDirectory = normalizeAbsolutePath(directory);

  if (
    !normalizedPath ||
    !normalizedDirectory ||
    (normalizedPath !== normalizedDirectory &&
      !normalizedPath.startsWith(`${normalizedDirectory}/`))
  ) {
    throw new Error("Conversation file path must stay inside the workspace");
  }

  return normalizedPath;
}

function hasConversationId(
  item: unknown,
): item is Record<string, unknown> & { id: string } {
  return isRecord(item) && typeof item.id === "string" && !!item.id.trim();
}

function requireDirectConversationInfo(item: unknown): DirectConversationInfo {
  if (!hasConversationId(item)) {
    throw invalidConversationResponse();
  }

  return {
    id: item.id.trim(),
    title: stringOrNull(item.title),
    created_at: readTimestamp(item, "created_at", "createdAt"),
    updated_at: readTimestamp(item, "updated_at", "updatedAt"),
    execution_status: stringOrNull(item.execution_status),
    max_budget_per_run: numberOrNull(item.max_budget_per_run),
    sandbox_status: stringOrNull(item.sandbox_status),
    runtime_info: normalizeRuntimeInfo(item.runtime_info),
    metrics: normalizeMetrics(item.metrics),
    stats: normalizeStats(item.stats),
    agent: normalizeAgent(item.agent),
    workspace: normalizeWorkspace(item.workspace),
    tags: normalizeTags(item.tags),
    launched_agent_profile: normalizeLaunchedAgentProfile(
      item.launched_agent_profile,
    ),
    sub_conversation_ids: normalizeSubConversationIds(
      item.sub_conversation_ids,
    ),
    parent_conversation_id: stringOrNull(item.parent_conversation_id),
    // SDK-runtime ACP model fields (populated when the agent-server supports
    // ``ConversationInfo.current_model_*``). Consumed by the conversation
    // adapter to drive the per-card chip's model text. Older agent-servers
    // omit these — adapter handles ``undefined`` / ``null`` gracefully.
    current_model_id: stringOrNull(item.current_model_id),
    current_model_name: stringOrNull(item.current_model_name),
    available_models: normalizeAcpModels(item.available_models),
    current_effort: stringOrNull(item.current_effort),
    available_efforts: normalizeAcpEfforts(item.available_efforts),
  };
}

/**
 * Validates a `GET /api/conversations?ids=...` response. The agent server
 * answers `null` for each id it does not have, so a `null` entry means "not
 * found" (the caller decides how to report it), not an incompatible response.
 */
function requireDirectConversationBatch(
  items: unknown,
): (DirectConversationInfo | null)[] {
  if (!Array.isArray(items)) {
    throw invalidConversationResponse();
  }
  return items.map((item) =>
    item === null ? null : requireDirectConversationInfo(item),
  );
}

function readConversationSearchPage(response: unknown): AppConversationPage {
  const page = Array.isArray(response) ? { items: response } : response;
  if (!isRecord(page) || !Array.isArray(page.items)) {
    throw invalidConversationResponse();
  }

  const result = toConversationPage({
    items: page.items
      .filter(hasConversationId)
      .map(requireDirectConversationInfo),
    next_page_id:
      typeof page.next_page_id === "string" ? page.next_page_id : null,
  });
  if (!Array.isArray(page.broken_items)) return result;

  const healthyCount = result.items.length;
  const existingIds = new Set(result.items.map(({ id }) => id));
  for (const rawItem of page.broken_items) {
    if (!hasConversationId(rawItem)) continue;
    const { reason } = rawItem;
    if (reason !== "metadata" && reason !== "state") continue;
    const item = requireDirectConversationInfo(rawItem);
    if (existingIds.has(item.id) || item.tags?.[LOCAL_PLANNER_PARENT_TAG_KEY]) {
      continue;
    }
    existingIds.add(item.id);
    result.items.push({
      ...toAppConversation(item),
      broken_reason: reason,
      conversation_url: null,
      session_api_key: null,
      execution_status: null,
      llm_model: null,
    });
  }
  if (result.items.length > healthyCount) {
    result.items.sort(
      (left, right) =>
        Date.parse(right.updated_at) - Date.parse(left.updated_at),
    );
  }
  return result;
}

const RUNTIME_STATUSES = new Set<string>([
  "idle",
  "running",
  "paused",
  "waiting_for_confirmation",
  "finished",
  "error",
  "stuck",
]);

function toRuntimeStatus(
  status: DirectConversationInfo["execution_status"],
): RuntimeConversationInfo["status"] {
  const nextStatus = status ?? "idle";
  return (
    RUNTIME_STATUSES.has(nextStatus) ? nextStatus : "idle"
  ) as RuntimeConversationInfo["status"];
}

function requireAppConversation(
  conversation: AppConversation | null | undefined,
  conversationId: string,
): AppConversation {
  if (!conversation) {
    throw new Error(`Conversation ${conversationId} was not found`);
  }
  return conversation;
}

const GITLAB_BROKER_ACCESS_LEVELS = new Set(["read", "read_write"]);

/**
 * Build the opt-in GitLab relay fields for a cloud start request. Only
 * called when the user explicitly opted in; the selection must match the
 * repository being launched. The server re-validates everything (it is the
 * authorization boundary) — this only refuses obviously inconsistent input
 * instead of sending it.
 *
 * The connection rides the existing `git_provider_id` field: the picked
 * connection (metadata) wins, the relay's only fills it when none was
 * picked, and a disagreement is refused so one request names one connection.
 */
function buildGitLabBrokerStartFields(
  selection: GitLabBrokerSelection,
  metadata: ConversationMetadata | null | undefined,
): Pick<AppConversationStartRequest, "gitlab_broker" | "git_provider_id"> {
  const pickedProviderId = metadata?.git_provider_id;
  const relayProviderId =
    typeof selection.gitProviderId === "number"
      ? selection.gitProviderId
      : null;
  if (
    !selection.project ||
    metadata?.git_provider !== "gitlab" ||
    metadata.selected_repository !== selection.project ||
    !GITLAB_BROKER_ACCESS_LEVELS.has(selection.access) ||
    (typeof pickedProviderId === "number" &&
      relayProviderId !== null &&
      pickedProviderId !== relayProviderId)
  ) {
    throw new Error(
      "GitLab relay selection does not match the selected repository.",
    );
  }
  return {
    gitlab_broker: { project: selection.project, access: selection.access },
    ...(typeof pickedProviderId !== "number" && relayProviderId !== null
      ? { git_provider_id: relayProviderId }
      : {}),
  };
}

/**
 * Options for {@link AgentServerConversationService.createConversation}.
 */
export interface CreateConversationOptions {
  initialUserMsg?: string;
  automationSetup?: boolean;
  automationSetupTags?: Record<string, string>;
  automationSetupContext?: string;
  /** The automation service's capabilities, for the setup assistant's form tool. */
  automationSetupCapabilities?: DeploymentCapabilities | null;
  conversationInstructions?: string;
  plugins?: PluginSpec[];
  metadata?: ConversationMetadata | null;
  workingDirOverride?: string;
  workspaceMode?: WorkspaceMode;
  parentConversationId?: string;
  agentType?: "default" | "plan";
  sandboxId?: string;
  /**
   * Cloud only: start a top-level conversation from this existing one, in its
   * sandbox and with its repositories. Needs `sandboxWorkspace`.
   */
  sourceConversationId?: string;
  /** Cloud only: where a conversation started from another keeps its files. */
  sandboxWorkspace?: SandboxWorkspace;
  // The saved AgentProfile the server builds the agent from (#3727). Required
  // on local; cloud without one launches the org's default (OpenHands #15060).
  agentProfileId?: string;
  agentProfileKind?: AgentKind;
  /**
   * Cloud only: whether the first message should be routed through the
   * active Model Router. The local path reads the toggle from its own
   * settings fetch. Threaded in by the caller from the warmed settings query
   * to avoid a settings round-trip on the cloud hot path.
   */
  runRouterAtConversationStart?: boolean;
  /**
   * Cloud only: whether a Model Router meta-profile is currently active. The
   * route-at-start suffix is only emitted when this is true AND
   * ``runRouterAtConversationStart`` is on — without an active meta-profile
   * the agent-server does not attach ``route_task_to_model``, so the
   * instruction would tell the agent to call a tool it lacks. Threaded in
   * by the caller from the warmed meta-profiles query.
   */
  hasActiveMetaProfile?: boolean;
  /** Local only: the launched profile carries a Model Router. */
  profileHasRouter?: boolean;
  /**
   * A home-page model pick was made before the first message, so the
   * route-at-start suffix should be suppressed for this single launch. The
   * home launch decides this once and threads it down so the local builder
   * needn't read UI state — child/`/new` launches omit it and route as usual.
   */
  suppressRouterAtStart?: boolean;
  /** Local only: the launched ACP profile's server, for the conversation tag. */
  acpServer?: string;
  // The LLM profile the launched agent profile runs. When set and no explicit
  // title_llm_profile preference exists, title generation uses this profile so
  // both the agent and its title use the same model.
  agentLlmProfileRef?: string | null;
  /** Local only: run the agent profile with this LLM profile instead of its own. */
  agentLlmProfileOverride?: string;
  /** Cloud only: run this conversation on the named LLM profile (`llm_profile`). */
  llmProfile?: string;
  /** Launch-only reasoning effort override for OpenHands agent profiles. */
  selectedReasoningEffort?: string;
  /**
   * Cloud only: opt-in Enterprise GitLab relay. Omitted unless the user
   * opted in; a local launch with it is refused, never run direct.
   */
  gitlabBroker?: GitLabBrokerSelection;
}

function getHttpErrorStatus(error: unknown): number | null {
  if (isSdkHttpStatusError(error, 422)) return 422;
  if (
    error &&
    typeof error === "object" &&
    "response" in error &&
    typeof (error as { response?: { status?: unknown } }).response?.status ===
      "number"
  ) {
    return (error as { response: { status: number } }).response.status;
  }
  return null;
}

/**
 * Detects an older Agent Server / Cloud backend rejecting the newer
 * `agent_launch_additions.selected_reasoning_effort` field as an unknown extra
 * input (`extra="forbid"` on Pydantic's `AgentLaunchAdditions`), so creation
 * can retry cleanly without that field instead of failing the launch.
 */
function isUnsupportedSelectedReasoningEffortError(error: unknown): boolean {
  if (getHttpErrorStatus(error) !== 422) return false;
  const body = getApiErrorBody(error);
  if (body && typeof body === "object" && "detail" in body) {
    const { detail } = body as { detail?: unknown };
    if (Array.isArray(detail)) {
      return detail.some((entry) => {
        if (!entry || typeof entry !== "object") return false;
        const { loc, type, msg } = entry as {
          loc?: unknown;
          type?: unknown;
          msg?: unknown;
        };
        const referencesField =
          Array.isArray(loc) &&
          loc.some((segment) => segment === "selected_reasoning_effort");
        const isExtraForbidden =
          type === "extra_forbidden" ||
          (typeof msg === "string" && /extra/i.test(msg));
        return referencesField && isExtraForbidden;
      });
    }
    if (typeof detail === "string") {
      return (
        detail.includes("selected_reasoning_effort") && /extra/i.test(detail)
      );
    }
  }
  return (
    error instanceof Error &&
    error.message.includes("selected_reasoning_effort") &&
    /extra/i.test(error.message)
  );
}

function stripSelectedReasoningEffortFromAdditions<
  T extends { agent_launch_additions?: unknown } | Record<string, unknown>,
>(payload: T): T {
  const additions = (payload as { agent_launch_additions?: unknown })
    .agent_launch_additions;
  if (!isRecord(additions) || !("selected_reasoning_effort" in additions)) {
    return payload;
  }
  const restAdditions = { ...additions };
  delete restAdditions.selected_reasoning_effort;
  const nextPayload = { ...payload } as Record<string, unknown>;
  if (Object.keys(restAdditions).length > 0) {
    nextPayload.agent_launch_additions = restAdditions;
  } else {
    delete nextPayload.agent_launch_additions;
  }
  return nextPayload as T;
}

class AgentServerConversationService {
  static async answerAskUser(
    conversationId: string,
    askId: string,
    answer: { optionIndex?: number; text?: string },
    runtime?: ConversationRuntimeContext | null,
  ) {
    if (
      getActiveBackend().backend.kind === "cloud" &&
      (!runtime?.conversationUrl || !runtime.sessionApiKey)
    ) {
      throw new Error("Conversation sandbox is still starting.");
    }
    return new ConversationClient(
      getAgentServerClientOptions(runtime ?? {}),
    ).answerAskUser(conversationId, askId, answer);
  }

  static async sendMessage(
    conversationId: string,
    message: SendMessageRequest,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<SendMessageResponse> {
    const active = getActiveBackend().backend;
    let conversationUrl = runtime?.conversationUrl ?? null;
    let sessionApiKey = runtime?.sessionApiKey ?? null;

    if (active.kind === "cloud") {
      // Cloud runtimes live at a per-conversation host whose URL + session
      // API key come from the App API. Resolve them first, then call the
      // runtime directly (CORS allowlisted for the Canvas origin).
      if (!conversationUrl || !sessionApiKey) {
        const [conversation] = await batchGetCloudConversations([
          conversationId,
        ]);
        conversationUrl = conversation?.conversation_url?.trim() ?? null;
        sessionApiKey = conversation?.session_api_key?.trim() ?? null;
      }

      if (!conversationUrl || !sessionApiKey) {
        throw new Error(CONVERSATION_SANDBOX_STARTING_MESSAGE);
      }
    }

    await new ConversationClient(
      getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
    ).sendEvent(conversationId, message, {
      run: true,
    });

    return message;
  }

  static async createConversation(
    options: CreateConversationOptions = {},
  ): Promise<AppConversationStartTask> {
    const {
      initialUserMsg,
      automationSetup,
      automationSetupTags,
      automationSetupContext,
      automationSetupCapabilities,
      conversationInstructions,
      plugins,
      metadata,
      workingDirOverride,
      workspaceMode,
      parentConversationId,
      agentType,
      sandboxId,
      sourceConversationId,
      sandboxWorkspace,
      agentProfileId,
      agentProfileKind,
      agentLlmProfileRef,
      agentLlmProfileOverride,
      profileHasRouter,
      acpServer,
      llmProfile,
      selectedReasoningEffort,
      gitlabBroker,
    } = options;
    const effectiveSelectedReasoningEffort =
      agentProfileKind === "acp" ? undefined : selectedReasoningEffort;

    if (getActiveBackend().backend.kind === "cloud") {
      // Cloud path mirrors OpenHands' frontend: build a flat
      // AppConversationStartRequest, POST /api/v1/app-conversations
      // (returns a WORKING task), and let the conversation route's
      // useTaskPolling drive it to READY. NO encrypted-settings
      // round-trip — the cloud backend holds secrets server-side.
      // When launching from a profile, send `agent_profile_id`; the backend
      // resolves it to agent_settings server-side.
      // The "Run on first message" toggle is threaded in by the caller
      // (from the warmed settings query) to avoid a settings round-trip on
      // this hot path; the local path reads it from its own settings fetch.
      const routerAtStartSuffix = buildRouterAtStartSystemSuffix(
        options.runRouterAtConversationStart ?? false,
        options.hasActiveMetaProfile ?? false,
      );
      const agentLaunchAdditions = {
        ...(routerAtStartSuffix
          ? { system_message_suffix_append: routerAtStartSuffix }
          : {}),
        ...(effectiveSelectedReasoningEffort
          ? { selected_reasoning_effort: effectiveSelectedReasoningEffort }
          : {}),
      };
      const request: AppConversationStartRequest = {
        generate_title_on_submit: true,
        initial_message: initialUserMsg
          ? {
              role: "user",
              content: [
                {
                  type: "text",
                  text:
                    automationSetup &&
                    agentProfileKind === "acp" &&
                    automationSetupContext
                      ? `${initialUserMsg}\n\n${automationSetupContext}`
                      : initialUserMsg,
                },
              ],
            }
          : null,
        title: conversationInstructions ?? null,
        selected_repository: metadata?.selected_repository ?? null,
        selected_branch: metadata?.selected_branch ?? null,
        git_provider: metadata?.git_provider ?? null,
        ...(metadata?.git_provider_id != null
          ? { git_provider_id: metadata.git_provider_id }
          : {}),
        plugins: plugins ?? null,
        parent_conversation_id: parentConversationId ?? null,
        agent_type: agentType,
        sandbox_id: sandboxId ?? null,
        ...(sourceConversationId && sandboxWorkspace
          ? {
              source_conversation_id: sourceConversationId,
              sandbox_workspace: sandboxWorkspace,
            }
          : {}),
        agent_profile_id: agentProfileId ?? null,
        ...(gitlabBroker
          ? buildGitLabBrokerStartFields(gitlabBroker, metadata)
          : {}),
        ...(llmProfile ? { llm_profile: llmProfile } : {}),
        ...(Object.keys(agentLaunchAdditions).length > 0
          ? { agent_launch_additions: agentLaunchAdditions }
          : {}),
        trigger: "gui",
        ...(automationSetup
          ? { tags: buildAutomationSetupModeTags(automationSetupTags) }
          : {}),
        ...(automationSetup && agentProfileKind !== "acp"
          ? {
              client_tools: [
                CANVAS_UI_CLIENT_TOOL,
                LAUNCH_CHILD_CONVERSATION_CLIENT_TOOL,
                buildAutomationFormUpdateClientTool(
                  automationSetupCapabilities,
                ),
              ],
              system_message_suffix: [
                AUTOMATION_SETUP_SYSTEM_SUFFIX,
                automationSetupContext,
              ]
                .filter(Boolean)
                .join("\n\n"),
            }
          : {}),
      };
      try {
        return await createCloudAppConversation(request);
      } catch (error) {
        if (
          effectiveSelectedReasoningEffort &&
          isUnsupportedSelectedReasoningEffortError(error)
        ) {
          return createCloudAppConversation(
            stripSelectedReasoningEffortFromAdditions(request),
          );
        }
        throw error;
      }
    }

    if (gitlabBroker) {
      // Never silently drop the relay choice and launch a direct local
      // conversation instead.
      throw new Error("The GitLab relay requires a cloud backend.");
    }

    if (!agentProfileId) {
      throw new Error("A local conversation needs an agent profile.");
    }
    const [settings, profiles] = await Promise.all([
      SettingsService.getSettings(),
      ProfilesService.listProfiles().catch(() => undefined),
    ]);
    const titleLlmProfile = resolveTitleLlmProfile(
      settings.title_llm_profile,
      profiles,
      agentLlmProfileRef,
    );
    const conversationId = randomUUID();
    const resolvedWorkspaceMode =
      workspaceMode ?? (workingDirOverride ? "local_repo" : "new_worktree");
    const inContainer = resolvedWorkspaceMode === "docker_container";
    const { workingDir, hooksProjectDir, isolated, runtimeSelectable } =
      await resolveNewConversationWorkspace({
        conversationId,
        workingDir: workingDirOverride,
        selectedRepository: metadata?.selected_repository,
        parentConversationId,
        inContainer,
      });
    // A server offering both runtimes is told which one; whatever its default
    // is, a host mode then runs on the host. Other servers keep their own.
    const conversationRuntime = inContainer
      ? "docker"
      : runtimeSelectable
        ? "local"
        : undefined;

    // Use encrypted settings to avoid exposing secrets in the browser
    const payload = await buildStartConversationRequestWithEncryptedSettings({
      settings,
      query: initialUserMsg,
      automationSetup,
      automationSetupTags,
      automationSetupContext,
      automationSetupCapabilities,
      conversationInstructions,
      plugins,
      conversationId,
      // The agent-server rejects a parent in a different workspace, so callers
      // launching a child must pass the parent's own `working_dir` as
      // `workingDirOverride` (see `resolveConversationWorkingDir`). Servers
      // older than 1.37.1 ignore the field and create an unlinked conversation.
      parentConversationId,
      workingDir,
      hooksProjectDir,
      worktree: !isolated && resolvedWorkspaceMode === "new_worktree",
      agentProfileId,
      agentProfileKind,
      llmProfileOverride: agentLlmProfileOverride,
      selectedReasoningEffort: effectiveSelectedReasoningEffort,
      profileHasRouter,
      suppressRouterAtStart: options.suppressRouterAtStart,
      acpServer,
      titleLlmProfile,
    });

    // Persist the selected workspace as a server-side conversation tag so local
    // sidebar grouping survives on another browser, device, or after cleared
    // localStorage (#17386), and the repository the same way (#15598).
    // localStorage below stays the warm cache for the creating client.
    const metadataTags = buildWorkspaceTags(workingDirOverride);
    if (metadata?.selected_repository) {
      metadataTags[REPOSITORY_TAG_KEY] = metadata.selected_repository;
    }
    if (metadata?.selected_branch) {
      metadataTags[SELECTED_BRANCH_TAG_KEY] = metadata.selected_branch;
    }
    if (metadata?.git_provider) {
      metadataTags[GIT_PROVIDER_TAG_KEY] = metadata.git_provider;
    }
    // An over-long value (a deep workspace path, a long branch) stays in
    // localStorage only, so it cannot block the conversation from starting.
    for (const [key, value] of Object.entries(metadataTags)) {
      if (value.length > TAG_VALUE_MAX_LENGTH) delete metadataTags[key];
    }
    if (Object.keys(metadataTags).length > 0) {
      const existingTags =
        payload.tags && typeof payload.tags === "object"
          ? (payload.tags as Record<string, string>)
          : {};
      payload.tags = { ...existingTags, ...metadataTags };
    }

    const telemetryDistinctId = await getTelemetryDistinctId();
    const conversationClient = new ConversationClient(
      getAgentServerClientOptions({ timeout: CREATE_CONVERSATION_TIMEOUT_MS }),
    );
    const startPayload = {
      ...payload,
      ...(conversationRuntime
        ? { conversation_runtime: conversationRuntime }
        : {}),
      ...(telemetryDistinctId ? { user_id: telemetryDistinctId } : {}),
    };
    let data: DirectConversationInfo;
    let shouldApplyReasoningEffortPostCreate = false;
    try {
      data =
        await conversationClient.createConversation<DirectConversationInfo>(
          startPayload,
        );
    } catch (error) {
      if (
        effectiveSelectedReasoningEffort &&
        isUnsupportedSelectedReasoningEffortError(error)
      ) {
        data =
          await conversationClient.createConversation<DirectConversationInfo>(
            stripSelectedReasoningEffortFromAdditions(startPayload),
          );
        shouldApplyReasoningEffortPostCreate = true;
      } else {
        throw error;
      }
    }
    if (
      shouldApplyReasoningEffortPostCreate &&
      effectiveSelectedReasoningEffort
    ) {
      const launchProfileName = agentLlmProfileOverride ?? agentLlmProfileRef;
      if (launchProfileName) {
        try {
          await this.switchReasoningEffort(
            data.id,
            effectiveSelectedReasoningEffort,
            { profileName: launchProfileName },
          );
        } catch {
          // Best-effort fallback on servers that predate selected_reasoning_effort.
        }
      }
    }
    const localBackend = getEffectiveLocalBackend();
    if (!localBackend) throw new NoBackendAvailableError();

    // A Docker conversation is recorded even without a workspace: hooks and
    // restarts read its workspace_mode.
    if (metadata?.selected_repository || workingDirOverride || inContainer) {
      // The agent-server runtime has no concept of selected repo/branch/
      // workspace, so persist the home-page selection client-side.
      // `toAppConversation` reads the repo/branch fields back to hydrate
      // the chat-page badges; `useHasAttachedSource` reads
      // `selected_workspace` to default the Files tab to Diff mode when
      // the user explicitly attached a local workspace.
      setStoredConversationMetadata(data.id, {
        selected_repository: metadata?.selected_repository ?? null,
        selected_branch: metadata?.selected_branch ?? null,
        git_provider: metadata?.git_provider ?? null,
        selected_workspace: workingDirOverride ?? null,
        workspace_mode: resolvedWorkspaceMode,
      });
    }

    return {
      id: data.id,
      created_by_user_id: null,
      status: "READY",
      detail: null,
      app_conversation_id: data.id,
      agent_server_url: localBackend.host,
      request: {
        initial_message: payload.initial_message as
          AppConversationStartRequest["initial_message"] | undefined,
        plugins: plugins ?? null,
      },
      created_at: data.created_at,
      updated_at: data.updated_at,
    };
  }

  static async createLocalPlanningConversation(
    parentConversationId: string,
    initialMessage?: string,
  ): Promise<AppConversation> {
    if (getActiveBackend().backend.kind === "cloud") {
      throw new Error("Local planning conversations require a local backend.");
    }

    const [parent] = await this.batchGetAppConversations([
      parentConversationId,
    ]);
    const workingDir =
      parent?.workspace?.working_dir ?? getAgentServerWorkingDir();

    // The planner must use the same workspace variety as the parent
    // conversation's server. A Docker execution server enforces one workspace
    // variety per server, so requesting LocalWorkspace for the planner would
    // be rejected.
    const executionRuntime = await fetchBackendExecutionRuntime();

    const payload =
      await buildStartPlanningConversationRequestWithEncryptedSettings({
        workingDir,
        parentConversationId,
        executionRuntime,
        // Pin the planner to the parent's own current model. Only meaningful
        // for "openhands"-kind parents: an ACP parent's active_profile is a
        // stale launch-time snapshot (/model is a no-op for ACP), not a live
        // value, so treating it as authoritative would pin the planner to
        // the wrong model instead of falling through to global settings.
        parentActiveProfileName:
          parent?.agent_kind === "openhands"
            ? (parent?.active_profile ?? null)
            : null,
        // Fallback when active_profile can't be resolved (e.g. an ACP parent).
        parentAgentProfileId:
          parent?.launched_agent_profile?.agent_profile_id ?? null,
        initialMessage,
      });

    const data = await new ConversationClient(
      getAgentServerClientOptions(),
    ).createConversation<DirectConversationInfo>(payload);

    // Client-side fallback only: agent-servers >= 1.37.1 persist the link via
    // `parent_conversation_id` and hand it back on the parent's
    // `sub_conversation_ids`, which is the source of truth. This hint covers
    // older backends that ignore the field.
    mergeStoredConversationMetadata(parentConversationId, {
      local_planning_conversation_id: data.id,
    });

    return toAppConversation(data);
  }

  /**
   * Ids of the conversations owned by `parentConversationId` on a local
   * backend — today that means its planner helper, the only child Canvas
   * creates locally.
   *
   * `sub_conversation_ids` is the generic server-derived child list, so each
   * child is kept only if it's tagged `plannerparent` for this parent —
   * otherwise deleting the parent would also delete an unrelated non-planner
   * child (e.g. a delegated sub-agent). The stored metadata hint is merged in
   * for agent-servers older than 1.37.1, which report no children at all.
   */
  static async getLocalPlanningConversationIds(
    parentConversationId: string,
    client?: ConversationClient,
  ): Promise<string[]> {
    if (!client && getActiveBackend().backend.kind === "cloud") return [];

    const ids = new Set<string>();

    try {
      const [parent] = await this.batchGetAppConversations(
        [parentConversationId],
        client,
      );
      const childIds = parent?.sub_conversation_ids ?? [];
      if (childIds.length > 0) {
        const children = await this.batchGetAppConversations(childIds, client);
        for (const child of children) {
          if (child && isPlannerConversationOf(child, parentConversationId)) {
            ids.add(child.id);
          }
        }
      }
    } catch (error) {
      // The stored hint below still covers the common case, and callers
      // (delete) must not be blocked by a failed lookup.
      console.warn(
        `Failed to read sub-conversations of ${parentConversationId}`,
        error,
      );
    }

    const stored =
      getStoredConversationMetadata(
        parentConversationId,
      )?.local_planning_conversation_id;
    if (stored) ids.add(stored);

    return [...ids];
  }

  static async getStartTask(
    taskId: string,
  ): Promise<AppConversationStartTask | null> {
    if (getActiveBackend().backend.kind === "cloud") {
      return getCloudAppConversationStartTask(taskId);
    }
    // Local agent-server creates conversations synchronously — every
    // local "task" is already READY when createConversation returns, so
    // there's nothing to poll for.
    return null;
  }

  static async getVSCodeUrl(
    conversationId: string,
    conversationUrl: string | null | undefined,
    sessionApiKey?: string | null,
  ): Promise<GetVSCodeUrlResponse> {
    // Local-only path. Cloud conversations take the VSCode URL from the
    // cloud-computed `sandbox.exposed_urls` (see `useUnifiedVSCodeUrl` +
    // `useCloudSandbox`); the runtime's own `/api/vscode/url` only knows its
    // internal `localhost:8001`, which the user's browser can't reach. Cloud
    // asks the runtime only for the editor token: `getVSCodeEditorToken`.
    const workspaceDir =
      await this.resolveConversationWorkingDir(conversationId);
    // Local mode: the typescript-client targets the local agent-server
    // directly via the conversationUrl override.
    const vscodeUrl = await new VSCodeClient(
      getAgentServerClientOptions({
        conversationId,
        conversationUrl,
        sessionApiKey,
      }),
    ).getUrl({
      baseUrl:
        typeof window !== "undefined" ? window.location.origin : undefined,
      workspaceDir,
    });

    return { vscode_url: vscodeUrl };
  }

  /**
   * Read the editor's connection token from the agent-server. Since
   * agent-server v1.67.0 it is random per process, not the session API key,
   * so the Cloud-computed editor URL cannot be trusted to carry it.
   */
  static async getVSCodeEditorToken(
    conversationUrl: string,
    sessionApiKey: string,
  ): Promise<string | null> {
    const vscodeUrl = await new VSCodeClient(
      getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
    ).getUrl();

    return getEditorToken(vscodeUrl);
  }

  /**
   * Read the editor's capability state from the agent-server.
   *
   * `/api/vscode/status` answers 200 with `enabled: false` when the
   * deployment set `enable_vscode: false`, which distinguishes "this
   * deployment offers no editor" from a transport, auth, or server
   * failure — `/api/vscode/url` answers 503 for the former and so
   * cannot be told apart from the latter.
   */
  static async getVSCodeStatus(
    conversationUrl: string | null | undefined,
    sessionApiKey?: string | null,
  ): Promise<VSCodeStatusResponse> {
    return new VSCodeClient(
      getAgentServerClientOptions({
        conversationUrl,
        sessionApiKey,
      }),
    ).getStatus();
  }

  static async resolveConversationWorkingDir(
    conversationId: string,
  ): Promise<string> {
    const [conversation] = await this.batchGetAppConversations([
      conversationId,
    ]);
    return conversation?.workspace?.working_dir ?? getAgentServerWorkingDir();
  }

  static async batchGetAppConversations(
    ids: string[],
    client?: ConversationClient,
  ): Promise<(AppConversation | null)[]> {
    if (ids.length === 0) return [];

    if (!client && getActiveBackend().backend.kind === "cloud") {
      return batchGetCloudConversations(ids);
    }

    const data: unknown = await (
      client ?? new ConversationClient(getAgentServerClientOptions())
    ).getConversations<DirectConversationInfo>(ids);

    return requireDirectConversationBatch(data).map((item) =>
      item ? toAppConversation(item) : null,
    );
  }

  static async updateConversationPublicFlag(
    conversationId: string,
    isPublic: boolean,
  ): Promise<AppConversation> {
    if (getActiveBackend().backend.kind !== "cloud") {
      throw new Error("Public sharing requires a cloud backend.");
    }
    return updateCloudConversationPublicFlag(conversationId, isPublic);
  }

  static async updateConversationRepository(
    conversationId: string,
    repository: string | null,
    branch?: string | null,
    gitProvider?: Provider | null,
    gitProviderId?: number | null,
  ): Promise<AppConversation> {
    // Cloud conversations keep the repository on the server, so other
    // browsers and server features see it. Best effort: an older server can
    // reject some names (e.g. Azure DevOps org/project/repo), and Connect Repo
    // must still work, so a failure keeps the local selection only.
    if (getActiveBackend().backend.kind === "cloud") {
      try {
        await updateCloudConversationRepository(
          conversationId,
          repository,
          branch ?? null,
          gitProvider ?? null,
          gitProviderId,
        );
      } catch (error) {
        console.warn(
          `Failed to save the repository of conversation ${conversationId}`,
          error,
        );
      }
    }
    if (repository) {
      // The previous id belongs to the previous repository, so drop it.
      const { git_provider_id: _previous, ...existing } =
        getStoredConversationMetadata(conversationId) ?? {};
      setStoredConversationMetadata(conversationId, {
        ...existing,
        selected_repository: repository,
        selected_branch: branch ?? null,
        git_provider: gitProvider ?? null,
        ...(gitProviderId != null ? { git_provider_id: gitProviderId } : {}),
      });
    } else {
      removeStoredConversationMetadata(conversationId);
    }
    const [conversation] = await this.batchGetAppConversations([
      conversationId,
    ]);
    return requireAppConversation(conversation, conversationId);
  }

  static async readConversationFile(
    conversationId: string,
    filePath?: string,
  ): Promise<string> {
    if (getActiveBackend().backend.kind === "cloud") {
      // Cloud exposes a per-conversation file endpoint; the sandbox
      // working dir is fixed (`/workspace/project`), so PLAN.md lives at
      // a known absolute path. Mirrors OpenHands' readConversationFile.
      const path = requirePathInsideDirectory(
        filePath ?? "/workspace/project/.agents_tmp/PLAN.md",
        "/workspace/project",
      );
      return readCloudConversationFile(conversationId, path);
    }

    const workingDir = await this.resolveConversationWorkingDir(conversationId);
    const path = requirePathInsideDirectory(
      filePath ?? `${workingDir}/.agents_tmp/PLAN.md`,
      workingDir,
    );
    return new FileClient(
      getAgentServerClientOptions({ conversationId, workingDir }),
    ).downloadTextFile(path);
  }

  static async downloadConversation(conversationId: string): Promise<Blob> {
    if (getActiveBackend().backend.kind === "cloud") {
      return downloadCloudConversation(conversationId);
    }

    return new FileClient(getAgentServerClientOptions()).downloadTrajectory(
      conversationId,
    );
  }

  /**
   * Hooks of the workspace a local conversation runs in, re-read on each call
   * so the dialog's Refresh picks up `.openhands/hooks.json` edits. Cloud has
   * no per-conversation hooks route, so it keeps an empty list.
   */
  static async getHooks(conversationId: string): Promise<GetHooksResponse> {
    if (!conversationId || !getEffectiveLocalBackend()) {
      return emptyHooksResponse();
    }
    const metadata = getStoredConversationMetadata(conversationId);
    const projectDir = await resolveConversationHooksProjectDir(
      metadata?.selected_workspace,
      metadata?.workspace_mode === "docker_container",
    );
    if (projectDir === null) return emptyHooksResponse();
    return toHooksResponse(await HooksService.fetchWorkspaceHooks(projectDir));
  }

  static async getRuntimeConversation(
    conversationId: string,
    conversationUrl: string | null | undefined,
    sessionApiKey?: string | null,
  ): Promise<RuntimeConversationInfo> {
    // Fetch directly from the per-conversation runtime agent-server at conversationUrl.
    const response = await new ConversationClient(
      getAgentServerClientOptions({
        conversationUrl,
        sessionApiKey,
      }),
    ).getConversation<DirectConversationInfo>(conversationId);
    const data = requireDirectConversationInfo(response);

    return {
      id: data.id,
      title: data.title?.trim()
        ? data.title
        : getDefaultConversationTitle(data.id),
      metrics: normalizeMetrics(data.metrics),
      created_at: data.created_at,
      updated_at: data.updated_at,
      status: toRuntimeStatus(data.execution_status),
      max_budget_per_run: data.max_budget_per_run,
      stats: data.stats ?? { usage_to_metrics: {} },
      available_models: toAcpModelOptions(data.available_models),
      current_effort: data.current_effort ?? null,
      available_efforts: toAcpEffortChoices(data.available_efforts),
    };
  }

  /**
   * Force condensation ("compact") of the conversation history via
   * `POST /api/conversations/{id}/condense`. Calls the conversation's own
   * runtime host directly (CORS allowlisted for the Canvas origin in cloud
   * mode), the same path used for sending events.
   */
  static async condenseConversation(
    conversationId: string,
    conversationUrl: string | null | undefined,
    sessionApiKey?: string | null,
  ): Promise<void> {
    const active = getActiveBackend().backend;

    // Symmetric with every other cloud runtime call in this module: on cloud
    // backends the condense endpoint lives on the per-conversation runtime
    // host, so a missing conversation URL is a caller bug, not a "no backend
    // configured" condition. Throw the specific message instead of letting
    // `getAgentServerClientOptions` surface a generic `NoBackendAvailableError`.
    if (active.kind === "cloud" && !conversationUrl) {
      throw new Error(
        "AgentServerConversationService.condenseConversation requires a conversation URL on cloud backends",
      );
    }

    await new ConversationClient(
      getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
    ).condenseConversation(conversationId);
  }

  static async searchConversations(
    limit: number = 20,
    pageId?: string,
  ): Promise<AppConversationPage> {
    if (getActiveBackend().backend.kind === "cloud") {
      return searchCloudConversations(limit, pageId);
    }

    const data = await new ConversationClient(
      getAgentServerClientOptions(),
    ).searchConversations({
      limit,
      page_id: pageId,
      sort_order: ConversationSortOrder.UPDATED_AT_DESC,
    });

    return readConversationSearchPage(data);
  }

  static createConversationDeletionScope(): ConversationDeletionScope {
    const { backend, orgId } = getActiveBackend();
    if (backend.kind === "cloud") {
      return {
        kind: "cloud",
        backend,
        orgId: activeOrgForBackend(backend),
      };
    }
    return {
      kind: "local",
      client: new ConversationClient(getAgentServerClientOptions()),
      backend,
      orgId,
    };
  }

  static async deleteConversation(
    conversationId: string,
    scope: ConversationDeletionScope = this.createConversationDeletionScope(),
    { broken = false }: { broken?: boolean } = {},
  ): Promise<void> {
    if (scope.kind === "cloud") {
      await deleteCloudConversation(conversationId, scope);
      removeStoredConversationMetadata(conversationId);
      return;
    }

    // The agent-server orphans children rather than cascading, and the local
    // planner helper is hidden from the conversation list by its
    // `plannerparent` tag — so without this it would survive its parent as an
    // invisible, unreachable conversation (plus its events and state).
    const planningConversationIds = broken
      ? []
      : await this.getLocalPlanningConversationIds(
          conversationId,
          scope.client,
        );

    const { client } = scope;
    await Promise.all(
      planningConversationIds.map(async (planningConversationId) => {
        try {
          await client.deleteConversation(planningConversationId);
        } catch (error) {
          // Already gone (or unreachable): never block deleting the parent the
          // user actually asked to remove.
          console.warn(
            `Failed to delete planning conversation ${planningConversationId}`,
            error,
          );
        }
        removeStoredConversationMetadata(planningConversationId);
      }),
    );

    await client.deleteConversation(conversationId);
    removeStoredConversationMetadata(conversationId);
  }

  static async updateConversationTitle(
    conversationId: string,
    title: string,
  ): Promise<AppConversation> {
    if (getActiveBackend().backend.kind === "cloud") {
      return updateCloudConversationTitle(conversationId, title);
    }

    await new ConversationClient(
      getAgentServerClientOptions(),
    ).updateConversation(conversationId, {
      title,
    });
    const [conversation] = await this.batchGetAppConversations([
      conversationId,
    ]);
    return requireAppConversation(conversation, conversationId);
  }

  /**
   * Replaces the conversation's complete server-side tag map (the local
   * agent-server PATCH is replace-all, so callers must merge user edits with
   * any reserved/internal keys before calling). Mirrors
   * `updateConversationTitle`; local agent-server conversations only — Cloud
   * callers go through {@link updateConversationTagFlags} or
   * {@link replaceConversationTags}, which use the app-server's merge patch
   * instead.
   */
  static async updateConversationTags(
    conversationId: string,
    tags: Record<string, string>,
  ): Promise<AppConversation> {
    await new ConversationClient(
      getAgentServerClientOptions(),
    ).updateConversation(conversationId, {
      tags,
    });
    const [conversation] = await this.batchGetAppConversations([
      conversationId,
    ]);
    return requireAppConversation(conversation, conversationId);
  }

  /**
   * Replaces the tag map `currentTags` with `nextTags` on either backend. The
   * local agent-server receives `nextTags` (its PATCH is replace-all). The
   * Cloud app-server's PATCH is a merge patch that rejects server-managed keys
   * even when unchanged, so it receives only the keys that differ: their new
   * value, or `null` for a key `nextTags` drops.
   */
  static async replaceConversationTags(
    conversationId: string,
    currentTags: Record<string, string> | null | undefined,
    nextTags: Record<string, string>,
  ): Promise<AppConversation> {
    if (getActiveBackend().backend.kind === "cloud") {
      const patch: Record<string, string | null> = {};
      for (const [key, value] of Object.entries(nextTags)) {
        if (currentTags?.[key] !== value) patch[key] = value;
      }
      for (const key of Object.keys(currentTags ?? {})) {
        if (!(key in nextTags)) patch[key] = null;
      }
      return updateCloudConversationTags(conversationId, patch);
    }
    return this.updateConversationTags(conversationId, nextTags);
  }

  /**
   * Sets or clears boolean conversation flags carried in server-side tags
   * (e.g. `pinned` / `archived`; see `conversation-tag-flags.ts`). Works on
   * both backends: the local agent-server receives the complete replacement
   * map derived from `currentTags` (its PATCH is replace-all), while the
   * Cloud app-server receives a merge patch that sets enabled keys and
   * deletes disabled ones, leaving every other tag untouched.
   */
  static async updateConversationTagFlags(
    conversationId: string,
    currentTags: Record<string, string> | null | undefined,
    changes: Record<string, boolean>,
  ): Promise<AppConversation> {
    if (getActiveBackend().backend.kind === "cloud") {
      return updateCloudConversationTags(
        conversationId,
        conversationTagFlagPatch(changes),
      );
    }

    await new ConversationClient(
      getAgentServerClientOptions(),
    ).updateConversation(conversationId, {
      tags: withConversationTagFlags(currentTags, changes),
    });
    const [conversation] = await this.batchGetAppConversations([
      conversationId,
    ]);
    return requireAppConversation(conversation, conversationId);
  }

  /**
   * Forks a conversation, copying event history up to and including
   * `fromEventId`. Local agent-server only; needs agent-server >= 1.31.0 for
   * `from_event_id` (older backends copy the whole conversation).
   */
  static async forkConversation(
    sourceConversationId: string,
    fromEventId: string,
    title?: string,
  ): Promise<DirectConversationInfo> {
    if (getActiveBackend().backend.kind === "cloud") {
      throw new Error(
        "Branching a conversation isn't supported on the cloud backend yet.",
      );
    }

    // `from_event_id` is accepted by `/fork` but not yet typed in
    // ForkConversationRequest (through client 1.32.0); the client forwards the
    // body verbatim, so cast to carry it. A title also suppresses the backend
    // auto-title, so the "(branch)" marker sticks.
    const data = await new ConversationClient(
      getAgentServerClientOptions(),
    ).forkConversation<DirectConversationInfo>(sourceConversationId, {
      from_event_id: fromEventId,
      ...(title ? { title } : {}),
    } as ForkConversationRequest & { from_event_id: string });

    // Carry over the source's client-side metadata (repo/branch/workspace/
    // profile/plugins) so the fork hydrates its chat-page badges the same way.
    const sourceMetadata = getStoredConversationMetadata(sourceConversationId);
    if (sourceMetadata) {
      setStoredConversationMetadata(data.id, sourceMetadata);
    }

    return data;
  }

  /**
   * Returns an event's `parent_id` (the fork point for branching *before* it),
   * or undefined at the root. Uses the single-event endpoint because the events
   * *search* API omits `parent_id`.
   */
  static async getEventParentId(
    conversationId: string,
    eventId: string,
  ): Promise<string | undefined> {
    const event = (await new ConversationClient(
      getAgentServerClientOptions(),
    ).getEvent(conversationId, eventId)) as { parent_id?: string | null };
    return event.parent_id ?? undefined;
  }

  /**
   * Switches the LLM profile for the running conversation when one is open.
   * Local conversations reuse an existing Model Router route for the saved
   * profile, or add one when missing, then pin the router to that route. This
   * keeps secrets and provider fixups on the
   * agent-server side and avoids direct client round-trips through /switch_llm.
   *
   * Without a conversationId (home page), this still activates the profile
   * globally so the next conversation starts with it. Cloud conversation
   * switches go through the conversation runtime so scoped profiles added after
   * launch are visible to the router.
   */
  static async switchProfile(
    conversationId: string | null,
    profileName: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<void> {
    const { backend } = getActiveBackend();

    if (backend.kind === "cloud") {
      // No conversation (home page): activate globally so the next
      // conversation starts with it. ProfilesService routes to the cloud
      // activate endpoint.
      if (!conversationId) {
        await ProfilesService.activateProfile(profileName);
        return;
      }
      await this.addModelRouterRoute(conversationId, profileName, runtime);
      const conversationClient = await getConversationRuntimeClient(
        conversationId,
        runtime,
      );
      await conversationClient.switchModelRouter(conversationId, profileName);
      return;
    }

    if (!conversationId) {
      await new ProfilesClient(getAgentServerClientOptions()).activateProfile(
        profileName,
      );
      return;
    }

    await this.addModelRouterRoute(conversationId, profileName);
    const conversationClient = new ConversationClient(
      getAgentServerClientOptions(),
    );
    await conversationClient.switchModelRouter(conversationId, profileName);
  }

  static async getConversationMcpConfig(
    conversationId: string,
  ): Promise<MCPConfig> {
    if (getActiveBackend().backend.kind === "cloud") return {};
    const info = await new ConversationClient(
      getAgentServerClientOptions(),
    ).getConversation<
      DirectConversationInfo & {
        agent?: { mcp_config?: MCPConfig | null } | null;
      }
    >(conversationId);
    return info.agent?.mcp_config ?? {};
  }

  static async getConversationSecretRefs(
    conversationId: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<{ names: string[]; includesAllSavedSecrets: boolean }> {
    const conversationClient = await getConversationRuntimeClient(
      conversationId,
      runtime,
    );
    const info =
      await conversationClient.getConversation<DirectConversationInfo>(
        conversationId,
      );
    const secretSources = info.secret_registry?.secret_sources;
    if (secretSources) {
      return {
        names: Object.keys(secretSources),
        includesAllSavedSecrets: false,
      };
    }
    const launchRefs = info.launched_agent_profile?.secret_refs;
    return {
      names: Array.isArray(launchRefs) ? launchRefs : [],
      includesAllSavedSecrets: launchRefs === null,
    };
  }

  static async listConversationLlmProfiles(
    conversationId: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<ProfileListResponse> {
    const profilesClient = await getConversationProfilesClient(
      conversationId,
      runtime,
    );
    return profilesClient.listProfiles();
  }

  static async getConversationLlmProfile(
    conversationId: string,
    profileName: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<ProfileDetailResponse> {
    const profilesClient = await getConversationProfilesClient(
      conversationId,
      runtime,
    );
    return profilesClient.getProfile(profileName, {
      exposeSecrets: "encrypted",
    });
  }

  static async saveConversationLlmProfile(
    conversationId: string,
    profileName: string,
    request: SaveProfileRequest,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<ProfileMutationResponse> {
    const profilesClient = await getConversationProfilesClient(
      conversationId,
      runtime,
    );
    const requestToSave = await addRuntimeOpenHandsCredentialIfNeeded(
      profilesClient,
      profileName,
      request,
    );
    return profilesClient.saveProfile(profileName, requestToSave);
  }

  static async getModelRouter(
    conversationId: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<ModelRouterStatus | null> {
    const conversationClient = await getConversationRuntimeClient(
      conversationId,
      runtime,
    );
    return conversationClient.getModelRouter(conversationId);
  }

  static async addModelRouterRoute(
    conversationId: string,
    profileName: string,
    runtime?: ConversationRuntimeContext | null,
  ): Promise<ModelRouterStatus | null> {
    const conversationClient = await getConversationRuntimeClient(
      conversationId,
      runtime,
    );
    const router = await conversationClient.getModelRouter(conversationId);
    if (router.routes?.some((route) => route.name === profileName)) {
      return router;
    }
    return conversationClient.addModelRouterRoute(
      conversationId,
      profileName,
      profileName,
    );
  }

  /**
   * Switches the reasoning effort of a native OpenHands conversation without
   * mutating the saved LLM profile.
   *
   * Prefers the native `POST /api/conversations/{id}/switch_reasoning_effort`
   * endpoint (software-agent-sdk#7446). Until the released
   * `@openhands/typescript-client` exposes it, this uses a copied client-ahead
   * wrapper around the SDK client's HttpClient, then falls back to a
   * conversation-scoped `switchLLM` call with the profile's encrypted config on
   * older servers that lack the endpoint (404/405). Validation errors (400/422)
   * from the native endpoint always surface directly.
   */
  static async switchReasoningEffort(
    conversationId: string,
    effort: string | null,
    options: {
      profileName?: string | null;
      runtime?: ConversationRuntimeContext | null;
    } = {},
  ): Promise<void> {
    const { profileName, runtime } = options;
    const conversationClient = await getConversationRuntimeClient(
      conversationId,
      runtime,
    );
    const switchResult = await switchReasoningEffortWithClientAheadApi(
      conversationClient,
      conversationId,
      effort,
    );
    if (switchResult === "switched") return;

    if (!profileName) {
      throw new Error(
        "Switching reasoning effort requires an active LLM profile on this server version.",
      );
    }
    const profile = await this.getConversationLlmProfile(
      conversationId,
      profileName,
      runtime,
    );
    await conversationClient.switchLLM(conversationId, {
      ...profile.config,
      reasoning_effort: effort,
    } as unknown as LLMConfig);
  }

  /**
   * Switches the model of a running ACP conversation in place via POST
   * /switch_acp_model — the ACP analog of {@link switchProfile}'s
   * conversation-scoped model swap. The agent-server calls the ACP wrapper's
   * ``session/set_model`` on the live session, preserving context. Mirrors
   * {@link switchProfile}'s
   * local-backend-only guard and per-conversation ConversationClient call.
   *
   * Works on a created-but-not-yet-run conversation too: the agent-server
   * treats a pre-first-run switch as a persist-only deferral (the model is
   * mirrored into the conversation's stored agent and applied when the session
   * starts). The home/no-conversation default is persisted via the active ACP
   * profile / Settings instead (see ``use-switch-acp-model``).
   */
  static async switchAcpModel(
    conversationId: string,
    model: string,
  ): Promise<void> {
    const { backend } = getActiveBackend();
    if (backend.kind === "cloud") {
      await callCloudProxy({
        backend,
        method: "POST",
        path: `/api/v1/app-conversations/${conversationId}/switch_acp_model`,
        body: { model },
      });
      return;
    }

    await new ConversationClient(getAgentServerClientOptions()).switchAcpModel(
      conversationId,
      model,
    );
  }

  /**
   * Switch a started ACP conversation's reasoning effort live (or persist it
   * for one not yet run). The ACP analog of {@link switchAcpModel}.
   */
  static async switchAcpEffort(
    conversationId: string,
    effort: string,
  ): Promise<void> {
    const { backend } = getActiveBackend();
    if (backend.kind === "cloud") {
      await callCloudProxy({
        backend,
        method: "POST",
        path: `/api/v1/app-conversations/${conversationId}/switch_acp_effort`,
        body: { effort },
      });
      return;
    }

    await new ConversationClient(getAgentServerClientOptions()).switchAcpEffort(
      conversationId,
      effort,
    );
  }
}

export default AgentServerConversationService;
