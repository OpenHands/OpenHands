import i18n from "#/i18n";
import { I18nKey } from "#/i18n/declaration";
import {
  compareAgentServerVersions,
  getCachedAgentServerVersion,
} from "#/api/agent-server-compatibility";
import {
  batchGetCloudConversations,
  createCloudAppConversation,
  getCloudAppConversationStartTask,
  pickCloudBackendForLaunch,
} from "#/api/cloud/conversation-service.api";
import { activeOrgForBackend } from "#/api/cloud/client";
import type { Backend } from "#/api/backend-registry/types";
import {
  getStoredConversationMetadata,
  type ConversationMetadata,
} from "#/api/conversation-metadata-store";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversationStartTask } from "#/api/conversation-service/agent-server-conversation-service.types";
import { buildRouterAtStartSystemSuffix } from "#/api/agent-server-adapter";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import { launchConversation } from "#/hooks/mutation/resolve-conversation-launch";
import { getQueryClient } from "#/query-client-config";
import SettingsService from "#/api/settings-service/settings-service.api";
import MetaProfilesService from "#/api/meta-profiles-service/meta-profiles-service.api";
import {
  CHILD_CONVERSATION_ISOLATIONS,
  CHILD_CONVERSATION_RESULT_PREFIX,
  CHILD_CONVERSATION_TARGETS,
  LAUNCH_CHILD_CONVERSATION_TOOL_NAME,
  MIN_AGENT_SERVER_VERSION_FOR_PARENT_LINK,
  type ChildConversationIsolation,
  type ChildConversationTarget,
} from "#/constants/child-conversation";
import type { LaunchChildConversationAction } from "#/types/agent-server/core";
import { isActionEvent } from "#/types/agent-server/type-guards";
import { buildAgentCanvasUrl } from "#/utils/base-path";
import { claimClientToolCall } from "#/utils/claim-client-tool-call";
import { postClientToolResult } from "./client-tool-result";
import {
  displayErrorToast,
  displaySuccessToast,
  displaySuccessToastWithLink,
} from "#/utils/custom-toast-handlers";

/** Cadence and ceiling for waiting on a Cloud sandbox to expose its id. */
const CLOUD_START_POLL_INTERVAL_MS = 3_000;
const CLOUD_START_POLL_TIMEOUT_MS = 180_000;

/** Cadence and ceilings for waiting on a child conversation to finish. */
const CHILD_WAIT_POLL_INTERVAL_MS = 1_000;
const DEFAULT_CHILD_WAIT_TIMEOUT_MS = 180_000;
const CHILD_FINISH_EVENT_PAGE_SIZE = 100;
const CHILD_BACKGROUND_DELETE_TIMEOUT_MS = 30 * 60 * 1_000;

/** Cloud and self-hosted Enterprise serve Agent Canvas here; the host root is the legacy UI. */
const CLOUD_AGENT_CANVAS_BASE_PATH = "/canvas";

const LEDGER_STORAGE_KEY_PREFIX = "openhands-child-conversation-launches:";

type CleanupOutcome = "retained" | "deleted" | "left running" | "delete failed";

interface LaunchSuccess {
  status: "launched";
  target: ChildConversationTarget;
  conversation_id: string | null;
  url: string | null;
  initial_status: string;
  title: string | null;
  /** Local only: the directory the child inherited from this conversation. */
  workspace?: string;
  /** Local only: which isolation mode was actually applied. */
  isolation?: ChildConversationIsolation;
  /**
   * Present when the applied isolation is not the one that was asked for,
   * explaining why and what it means for the child.
   */
  isolation_note?: string;
  /** Cloud only: poll this if `conversation_id` is still null. */
  start_task_id?: string;
  /** Cloud only: which connected Cloud backend the child was launched on. */
  backend?: string;
  /** Whether the parent/child link was persisted server-side. */
  parent_link: boolean;
  /** Present when `parent_link` is false, explaining why. */
  parent_link_note?: string;
  /** Present when wait_for_response=true, indicating the child completed. */
  finished?: boolean;
  /** Present when wait_for_response=true, holding the FinishAction message. */
  finish_message?: string | null;
  /** Present when wait_for_response=true, indicating cleanup status. */
  cleanup_outcome?: CleanupOutcome;
}

interface LaunchFailure {
  status: "error";
  error: string;
  guidance: string;
  conversation_id?: string | null;
  cleanup_outcome?: CleanupOutcome;
  start_task_id?: string | null;
}

export type LaunchChildConversationResult = LaunchSuccess | LaunchFailure;

interface ValidatedParams {
  target: ChildConversationTarget;
  task: string;
  title: string | null;
  repository: string | null;
  branch: string | null;
  isolation: ChildConversationIsolation;
  waitForResponse: boolean;
  timeoutSeconds: number | null;
  deleteOnFinish: boolean;
  deleteOnTimeout: boolean;
}

const failure = (
  error: string,
  guidance: string,
  extra: Partial<
    Pick<LaunchFailure, "conversation_id" | "cleanup_outcome" | "start_task_id">
  > = {},
): LaunchFailure => ({
  status: "error",
  error,
  guidance,
  ...extra,
});

const quoted = (values: readonly string[]) =>
  values.map((value) => `"${value}"`).join(" or ");

const blankToNull = (value: string | null | undefined) => {
  const trimmed = value?.trim();
  return trimmed ? trimmed : null;
};

/**
 * Validate what the agent-server cannot.
 *
 * The tool's JSON Schema is turned into a pydantic model with `extra="forbid"`,
 * so unknown/misspelled parameter names, missing required parameters and wrong
 * types already fail server-side with a corrective message. `enum` is the gap:
 * the SDK advertises it to the LLM but drops it when building the model, so a
 * misspelled `target` reaches us intact and must be rejected here. The
 * cross-target rules (cloud-only / local-only parameters) are ours to enforce
 * too, since a schema cannot express them.
 */
function validateLaunchParams(
  action: LaunchChildConversationAction,
):
  | { ok: true; params: ValidatedParams }
  | { ok: false; failure: LaunchFailure } {
  const target = action.target as ChildConversationTarget;
  if (!CHILD_CONVERSATION_TARGETS.includes(target)) {
    return {
      ok: false,
      failure: failure(
        `Unknown target ${JSON.stringify(action.target)}.`,
        `\`target\` must be exactly ${quoted(CHILD_CONVERSATION_TARGETS)}. Nothing was launched — call ${LAUNCH_CHILD_CONVERSATION_TOOL_NAME} again with a valid target.`,
      ),
    };
  }

  const task = blankToNull(action.task);
  if (!task) {
    return {
      ok: false,
      failure: failure(
        "`task` is empty.",
        "`task` must be a self-contained brief: the child conversation cannot see this one, so state the goal, constraints and expected output.",
      ),
    };
  }

  const repository = blankToNull(action.repository);
  const branch = blankToNull(action.branch);
  const isolation = blankToNull(
    action.isolation,
  ) as ChildConversationIsolation | null;

  if (target === "local" && (repository || branch)) {
    return {
      ok: false,
      failure: failure(
        '`repository`/`branch` were passed with target="local".',
        'A local child always runs in this conversation\'s workspace. Drop `repository` and `branch`, or use target="cloud" to run against a repository in a Cloud sandbox.',
      ),
    };
  }

  if (target === "cloud" && isolation) {
    return {
      ok: false,
      failure: failure(
        '`isolation` was passed with target="cloud".',
        'Cloud children always run in their own isolated sandbox. Drop `isolation`, or use target="local" to choose between "worktree" and "shared".',
      ),
    };
  }

  if (branch && !repository) {
    return {
      ok: false,
      failure: failure(
        "`branch` was passed without `repository`.",
        'Pass `repository` as "owner/repo" alongside `branch`, or drop `branch` to use the repository\'s default branch.',
      ),
    };
  }

  if (isolation && !CHILD_CONVERSATION_ISOLATIONS.includes(isolation)) {
    return {
      ok: false,
      failure: failure(
        `Unknown isolation ${JSON.stringify(action.isolation)}.`,
        `\`isolation\` must be exactly ${quoted(CHILD_CONVERSATION_ISOLATIONS)}. Nothing was launched — call ${LAUNCH_CHILD_CONVERSATION_TOOL_NAME} again with a valid isolation.`,
      ),
    };
  }

  const waitForResponse = Boolean(action.wait_for_response);
  let timeoutSeconds: number | null = null;
  if (
    waitForResponse &&
    action.timeout_seconds !== undefined &&
    action.timeout_seconds !== null
  ) {
    const rawTimeout = action.timeout_seconds;
    if (
      typeof rawTimeout !== "number" ||
      !Number.isFinite(rawTimeout) ||
      rawTimeout <= 0
    ) {
      return {
        ok: false,
        failure: failure(
          "`timeout_seconds` must be a positive number.",
          "`timeout_seconds` must be a positive number of seconds when `wait_for_response` is true. Omit it to use the default 180-second timeout. Nothing was launched — call the tool again with a positive timeout.",
        ),
      };
    }
    timeoutSeconds = rawTimeout;
  }

  const deleteOnFinish = waitForResponse && Boolean(action.delete_on_finish);
  const deleteOnTimeout = waitForResponse && Boolean(action.delete_on_timeout);
  if (
    waitForResponse &&
    target === "cloud" &&
    (deleteOnFinish || deleteOnTimeout)
  ) {
    return {
      ok: false,
      failure: failure(
        '`delete_on_finish`/`delete_on_timeout` were passed with target="cloud".',
        'Deleting the child conversation is only supported for target="local". Drop the delete options or use target="local". Nothing was launched — call the tool again with valid parameters.',
      ),
    };
  }

  return {
    ok: true,
    params: {
      target,
      task,
      title: blankToNull(action.title),
      repository,
      branch,
      isolation: isolation ?? "worktree",
      waitForResponse,
      timeoutSeconds,
      deleteOnFinish,
      deleteOnTimeout,
    },
  };
}

function absoluteCanvasUrl(path: string) {
  return buildAgentCanvasUrl(path);
}

/**
 * `parent_conversation_id` on the local start request landed in agent-server
 * 1.37.1. Older servers ignore unknown fields, so the child is created without
 * the link — report that rather than letting the agent assume a relationship
 * that does not exist.
 */
function localParentLinkNote(): string | null {
  const version = getCachedAgentServerVersion();
  if (!version) return null;
  const comparison = compareAgentServerVersions(
    version,
    MIN_AGENT_SERVER_VERSION_FOR_PARENT_LINK,
  );
  if (comparison === null || comparison >= 0) return null;
  return `Agent server ${version} does not persist parent/child conversation links (needs ${MIN_AGENT_SERVER_VERSION_FOR_PARENT_LINK}); the child was created but is not linked to this conversation.`;
}

/**
 * Whether the parent's workspace can host a git worktree.
 *
 * A conversation started without a repository or an attached workspace runs in
 * a scratch directory that is `git init`-ed but never committed to. `git
 * worktree add` cannot branch from an unborn HEAD, and the agent-server raises
 * the resulting error straight out of its start-conversation handler as a 500,
 * so asking for a worktree there fails the whole launch. Conversation metadata
 * is only persisted when a repository or an explicit workspace was chosen (see
 * `createConversation`), so its absence pinpoints exactly those scratch
 * workspaces. Anything else is attempted and falls back on failure, because the
 * frontend cannot inspect the workspace's git state directly.
 */
const parentSupportsWorktree = (
  metadata: ConversationMetadata | null,
): boolean => !!(metadata?.selected_repository || metadata?.selected_workspace);

const SHARED_FALLBACK_CONSEQUENCE =
  "The child was launched in this conversation's directory instead, so it can see work in progress here and the two agents may conflict over the same files.";

/** The parent's Agent Profile and current LLM, so the child stays in its scope. */
async function parentProfileLaunch(parentConversationId: string) {
  const [parent] =
    await AgentServerConversationService.batchGetAppConversations([
      parentConversationId,
    ]);
  const { backend, orgId } = getActiveBackend();
  return {
    queryClient: getQueryClient(),
    backendId: backend.id,
    orgId,
    isCloud: false,
    agentProfileId: parent?.launched_agent_profile?.agent_profile_id,
    llmProfile:
      parent?.agent_kind === "openhands" ? parent.active_profile : null,
  };
}

async function launchLocalChild(
  params: ValidatedParams,
  parentConversationId: string,
): Promise<LaunchChildConversationResult> {
  // The agent-server rejects a parent whose workspace differs from the child's,
  // so the child requests the parent's own directory. `worktree` then carves an
  // isolated worktree out of it, which is what keeps siblings from colliding.
  const workspace =
    await AgentServerConversationService.resolveConversationWorkingDir(
      parentConversationId,
    );
  const parentMetadata = getStoredConversationMetadata(parentConversationId);
  const profileLaunch = await parentProfileLaunch(parentConversationId);

  const createChild = (isolation: ChildConversationIsolation) =>
    launchConversation(profileLaunch, {
      initialUserMsg: params.task,
      metadata: parentMetadata
        ? {
            selected_repository: parentMetadata.selected_repository,
            selected_branch: parentMetadata.selected_branch,
            git_provider: parentMetadata.git_provider,
          }
        : null,
      workingDirOverride: workspace,
      workspaceMode: isolation === "shared" ? "local_repo" : "new_worktree",
      parentConversationId,
    });

  let isolation = params.isolation;
  let isolationNote: string | null = null;

  if (isolation === "worktree" && !parentSupportsWorktree(parentMetadata)) {
    isolation = "shared";
    isolationNote = `This conversation's workspace is a scratch directory with no commits, which git cannot cut a worktree from. ${SHARED_FALLBACK_CONSEQUENCE}`;
  }

  let startTask;
  try {
    startTask = await createChild(isolation);
  } catch (worktreeError) {
    if (isolation !== "worktree") throw worktreeError;
    // Creating the worktree is the one part of a local launch that can fail on
    // an otherwise healthy workspace, so retry without it rather than losing
    // the launch. Anything else fails both attempts and is reported as-is.
    try {
      startTask = await createChild("shared");
    } catch {
      throw worktreeError;
    }
    isolation = "shared";
    isolationNote = `Creating a git worktree in this conversation's workspace failed (${worktreeError instanceof Error ? worktreeError.message : String(worktreeError)}). ${SHARED_FALLBACK_CONSEQUENCE}`;
  }

  const conversationId = startTask.app_conversation_id ?? startTask.id;

  if (params.title) {
    // Local start requests carry no title — only `autotitle`. Best effort: a
    // failed rename must not fail the launch.
    await AgentServerConversationService.updateConversationTitle(
      conversationId,
      params.title,
    ).catch(() => undefined);
  }

  const parentLinkNote = localParentLinkNote();
  return {
    status: "launched",
    target: "local",
    conversation_id: conversationId,
    url: absoluteCanvasUrl(`/conversations/${conversationId}`),
    initial_status: startTask.status,
    title: params.title,
    workspace,
    isolation,
    ...(isolationNote ? { isolation_note: isolationNote } : {}),
    parent_link: !parentLinkNote,
    ...(parentLinkNote ? { parent_link_note: parentLinkNote } : {}),
  };
}

const delay = (ms: number) =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

interface ChildRuntimeTarget {
  conversationUrl: string | null;
  sessionApiKey: string | null;
}

const cleanupOutcomeSentence = (outcome: CleanupOutcome) => {
  if (outcome === "deleted") return "The child conversation was deleted.";
  if (outcome === "left running") {
    return "The child conversation was left running.";
  }
  return "Deleting the child conversation failed; it may still exist.";
};

async function findFinishMessage(
  conversationId: string,
  runtime: ChildRuntimeTarget,
): Promise<string | null> {
  let pageId: string | undefined;
  const seenPages = new Set<string>();
  while (true) {
    const page = await AgentServerConversationService.searchEvents(
      conversationId,
      runtime.conversationUrl,
      runtime.sessionApiKey,
      {
        limit: CHILD_FINISH_EVENT_PAGE_SIZE,
        sortOrder: "TIMESTAMP_DESC",
        strictPagination: true,
        ...(pageId ? { pageId } : {}),
      },
    );
    for (const event of page.items ?? []) {
      if (isActionEvent(event) && event.action.kind === "FinishAction") {
        return event.action.message?.trim() || null;
      }
    }
    const nextPageId = page.next_page_id ?? null;
    if (!nextPageId || seenPages.has(nextPageId)) return null;
    seenPages.add(nextPageId);
    pageId = nextPageId;
  }
}

async function deleteChildWhenFinished(
  conversationId: string,
  runtime: ChildRuntimeTarget,
): Promise<void> {
  const deadline = Date.now() + CHILD_BACKGROUND_DELETE_TIMEOUT_MS;
  while (Date.now() < deadline) {
    await delay(
      Math.min(CHILD_WAIT_POLL_INTERVAL_MS, Math.max(0, deadline - Date.now())),
    );
    try {
      const info = await AgentServerConversationService.getRuntimeConversation(
        conversationId,
        runtime.conversationUrl,
        runtime.sessionApiKey,
      );
      if (info.status === "finished") {
        await AgentServerConversationService.deleteConversation(
          conversationId,
        ).catch(() => undefined);
        return;
      }
      if (info.status === "error" || info.status === "stuck") return;
    } catch {
      // Keep polling; the child runtime may be briefly unreachable.
    }
  }
}

async function waitForChildConversation(
  launch: LaunchSuccess,
  params: ValidatedParams,
  runtime: ChildRuntimeTarget,
  deadlineOverride?: number,
): Promise<LaunchChildConversationResult> {
  const conversationId = launch.conversation_id;
  if (!conversationId) {
    return failure(
      "The child conversation has not been assigned an id yet.",
      "Wait for the child to finish starting, or call the tool again without wait_for_response.",
    );
  }

  const timeoutMs =
    params.timeoutSeconds !== null
      ? params.timeoutSeconds * 1_000
      : DEFAULT_CHILD_WAIT_TIMEOUT_MS;
  const deadline = deadlineOverride ?? Date.now() + timeoutMs;

  while (true) {
    let status: string | null = null;
    try {
      const info = await AgentServerConversationService.getRuntimeConversation(
        conversationId,
        runtime.conversationUrl,
        runtime.sessionApiKey,
      );
      status = info.status;
    } catch {
      status = null;
    }

    if (status === "error" || status === "stuck") {
      return failure(
        `Child conversation ${conversationId} stopped with status "${status}".`,
        "The child conversation failed or became stuck before it could finish. Report the child and its status to the user.",
        { conversation_id: conversationId },
      );
    }

    if (status === "finished") {
      let finishMessage: string | null;
      try {
        finishMessage = await findFinishMessage(conversationId, runtime);
      } catch (error) {
        return failure(
          `Child conversation ${conversationId} finished, but its finish message could not be read: ${error instanceof Error ? error.message : String(error)}.`,
          "The child completed, but reading its events failed. Report this to the user; check the Agent Server or Cloud connection, or open the child conversation directly.",
          { conversation_id: conversationId },
        );
      }
      if (!finishMessage) {
        return failure(
          `Child conversation ${conversationId} finished without a finish message.`,
          "The child conversation completed but did not produce a FinishAction message. Report this to the user.",
          { conversation_id: conversationId },
        );
      }

      let cleanupOutcome: CleanupOutcome = "retained";
      if (params.deleteOnFinish && params.target === "local") {
        try {
          await AgentServerConversationService.deleteConversation(
            conversationId,
          );
          cleanupOutcome = "deleted";
        } catch {
          cleanupOutcome = "delete failed";
        }
      }

      return {
        ...launch,
        finished: true,
        finish_message: finishMessage,
        cleanup_outcome: cleanupOutcome,
      };
    }

    const remaining = deadline - Date.now();
    if (remaining <= 0) break;
    await delay(Math.min(CHILD_WAIT_POLL_INTERVAL_MS, remaining));
  }

  let cleanupOutcome: CleanupOutcome = "left running";
  if (params.deleteOnTimeout && params.target === "local") {
    try {
      await AgentServerConversationService.interruptConversation(
        conversationId,
        runtime.conversationUrl,
        runtime.sessionApiKey,
      );
    } catch {
      // Even if interrupting fails, still remove the conversation below.
    }
    try {
      await AgentServerConversationService.deleteConversation(conversationId);
      cleanupOutcome = "deleted";
    } catch {
      cleanupOutcome = "delete failed";
    }
  } else if (params.deleteOnFinish && params.target === "local") {
    void deleteChildWhenFinished(conversationId, runtime);
  }

  const timeoutSeconds =
    params.timeoutSeconds ?? DEFAULT_CHILD_WAIT_TIMEOUT_MS / 1_000;
  return failure(
    `Timed out waiting for child conversation ${conversationId} to finish after ${timeoutSeconds}s.`,
    `The wait timeout expired before the child conversation finished processing. ${cleanupOutcomeSentence(cleanupOutcome)}`,
    { conversation_id: conversationId, cleanup_outcome: cleanupOutcome },
  );
}

/**
 * Wait for the Cloud start task to expose its conversation id.
 *
 * The Cloud API provisions a sandbox asynchronously and only fills in
 * `app_conversation_id` once the task reaches READY, so without this the agent
 * would get a result with no conversation to open. Bounded: on timeout the
 * caller reports the still-provisioning task instead of hanging.
 */
async function waitForCloudConversationId(
  task: AppConversationStartTask,
  backend: Backend,
  deadlineOverride?: number,
): Promise<AppConversationStartTask> {
  const deadline = deadlineOverride ?? Date.now() + CLOUD_START_POLL_TIMEOUT_MS;
  let latest = task;
  while (!latest.app_conversation_id && latest.status !== "ERROR") {
    const remaining = deadline - Date.now();
    if (remaining <= 0) break;

    await delay(Math.min(CLOUD_START_POLL_INTERVAL_MS, remaining));

    const next = await getCloudAppConversationStartTask(
      latest.id,
      backend,
    ).catch(() => null);
    if (!next) break;
    latest = next;
  }
  return latest;
}

async function launchCloudChild(
  params: ValidatedParams,
  parentConversationId: string,
): Promise<LaunchChildConversationResult> {
  const backend = pickCloudBackendForLaunch();
  if (!backend) {
    return failure(
      "No OpenHands Cloud backend is connected in Agent Canvas.",
      'Ask the user to connect OpenHands Cloud from the backend picker, then call this tool again — or relaunch now with target="local".',
    );
  }

  const parentMetadata = getStoredConversationMetadata(parentConversationId);
  // The cloud child path bypasses `createConversation`, so read the
  // "Run on first message" toggle here to stamp the router instruction
  // onto the launch additions (the local child path reads it inside its own
  // settings fetch via the encrypted-settings builder). The meta-profiles
  // fetch is gated on the toggle so the default-off path issues no extra
  // request; when on, the suffix is only emitted if a router is actually
  // attached — failing closed if the endpoint is unreachable.
  const cloudSettings = await SettingsService.getSettings();
  const cloudMetaProfiles = cloudSettings.run_router_at_conversation_start
    ? await MetaProfilesService.listMetaProfiles().catch(() => null)
    : null;
  const routerAtStartSuffix = buildRouterAtStartSystemSuffix(
    cloudSettings.run_router_at_conversation_start,
    !!cloudMetaProfiles?.active_meta_profile,
  );
  const waitTimeoutMs = params.waitForResponse
    ? params.timeoutSeconds !== null
      ? params.timeoutSeconds * 1_000
      : DEFAULT_CHILD_WAIT_TIMEOUT_MS
    : null;
  const waitDeadline =
    waitTimeoutMs !== null ? Date.now() + waitTimeoutMs : undefined;

  const startTask = await createCloudAppConversation(
    {
      initial_message: {
        role: "user",
        content: [{ type: "text", text: params.task }],
      },
      title: params.title,
      // Fall back to this conversation's repository so a bare `target: "cloud"`
      // call still lands the child on the code the user is working on. The
      // provider only travels with the inherited repository — it may not apply
      // to one the agent named itself.
      selected_repository:
        params.repository ?? parentMetadata?.selected_repository ?? null,
      selected_branch: params.branch ?? null,
      git_provider: params.repository
        ? null
        : (parentMetadata?.git_provider ?? null),
      ...(!params.repository && parentMetadata?.git_provider_id != null
        ? { git_provider_id: parentMetadata.git_provider_id }
        : {}),
      // The parent runs on the local agent-server, so its id means nothing to
      // Cloud. Sending it would only hide the child from the Cloud
      // conversation list, which filters out anything with a parent.
      parent_conversation_id: null,
      ...(routerAtStartSuffix
        ? {
            agent_launch_additions: {
              system_message_suffix_append: routerAtStartSuffix,
            },
          }
        : {}),
    },
    backend,
  );

  const settled = await waitForCloudConversationId(
    startTask,
    backend,
    waitDeadline,
  );
  if (settled.status === "ERROR") {
    return failure(
      settled.detail || "The Cloud conversation failed to start.",
      'The Cloud sandbox could not be provisioned. Report this to the user; you can retry, or fall back to target="local".',
    );
  }

  const conversationId = settled.app_conversation_id;
  const launchSuccess: LaunchSuccess = {
    status: "launched",
    target: "cloud",
    conversation_id: conversationId,
    url: conversationId
      ? `${backend.host.replace(/\/$/, "")}${CLOUD_AGENT_CANVAS_BASE_PATH}/conversations/${conversationId}`
      : null,
    initial_status: settled.status,
    title: params.title,
    start_task_id: settled.id,
    backend: backend.name,
    // Cloud children of a local parent carry no server-side link; see above.
    parent_link: false,
    parent_link_note:
      "This conversation runs on the local agent server, so OpenHands Cloud has no parent to link the child to.",
  };

  if (!params.waitForResponse) return launchSuccess;

  if (!conversationId) {
    const timeoutSeconds =
      params.timeoutSeconds ?? DEFAULT_CHILD_WAIT_TIMEOUT_MS / 1_000;
    return failure(
      `Cloud start task ${settled.id} did not expose a child conversation id within the ${timeoutSeconds}s wait.`,
      `Report start task ${settled.id} and its status (${settled.status}) to the user. Do not launch another child; the original Cloud conversation may still be provisioning — check the conversation list before retrying.`,
      { start_task_id: settled.id },
    );
  }

  let conversationUrl = settled.agent_server_url;
  let sessionApiKey: string | null = null;
  try {
    const [cloudConversation] = await batchGetCloudConversations(
      [conversationId],
      { backend, orgId: activeOrgForBackend(backend) },
    );
    conversationUrl = cloudConversation?.conversation_url ?? conversationUrl;
    sessionApiKey = cloudConversation?.session_api_key ?? null;
  } catch (error) {
    return failure(
      `Child conversation ${conversationId} was launched, but its runtime connection could not be read: ${error instanceof Error ? error.message : String(error)}.`,
      "Report the launch and its URL to the user; the child is still available. Retrying the launch would create another child.",
      { conversation_id: conversationId },
    );
  }

  if (!conversationUrl) {
    return failure(
      `Child conversation ${conversationId} was launched, but its runtime URL is not available yet.`,
      "Report the launch and its URL to the user; wait for the child runtime to become ready before polling it.",
      { conversation_id: conversationId },
    );
  }

  return waitForChildConversation(
    launchSuccess,
    params,
    {
      conversationUrl,
      sessionApiKey,
    },
    waitDeadline,
  );
}

/**
 * Hand the outcome back to the agent and the user.
 *
 * Client tools are acknowledged by the agent-server before the browser does any
 * work, so a message is the only way to give the agent the child's id or tell
 * it how to fix a malformed call. `sendMessage` runs the agent, which is what
 * makes it relay the result to the user in its next turn.
 */
async function reportLaunchResult(
  parentConversationId: string,
  result: LaunchChildConversationResult,
) {
  if (result.status === "error") {
    displayErrorToast(
      i18n.t(I18nKey.CHILD_CONVERSATION$LAUNCH_FAILED, {
        error: result.error,
      }),
    );
  } else if (result.url) {
    const label = i18n.t(
      result.target === "cloud"
        ? I18nKey.CHILD_CONVERSATION$LAUNCHED_CLOUD
        : I18nKey.CHILD_CONVERSATION$LAUNCHED_LOCAL,
    );
    if (result.cleanup_outcome === "deleted") {
      displaySuccessToast(label);
    } else {
      displaySuccessToastWithLink(
        label,
        i18n.t(I18nKey.CHILD_CONVERSATION$OPEN),
        result.url,
      );
    }
  }

  // Skipped during a `/goal` loop; the toast above still tells the user.
  await postClientToolResult(
    parentConversationId,
    CHILD_CONVERSATION_RESULT_PREFIX,
    result,
  );
}

/**
 * Execute a `launch_child_conversation` tool call.
 *
 * Never rejects: every failure is turned into corrective guidance for the
 * agent, because the agent-server has already told it the call succeeded.
 */
export async function handleLaunchChildConversationAction(
  action: LaunchChildConversationAction,
  parentConversationId: string,
  toolCallId: string,
): Promise<void> {
  // A launch is not idempotent — on Cloud, a replay would start a second,
  // billable conversation.
  if (
    !claimClientToolCall(
      `${LEDGER_STORAGE_KEY_PREFIX}${parentConversationId}`,
      toolCallId,
    )
  ) {
    return;
  }

  const validation = validateLaunchParams(action);
  let result: LaunchChildConversationResult;
  if (!validation.ok) {
    result = validation.failure;
  } else {
    try {
      if (validation.params.target === "cloud") {
        result = await launchCloudChild(
          validation.params,
          parentConversationId,
        );
      } else {
        result = await launchLocalChild(
          validation.params,
          parentConversationId,
        );
        if (result.status === "launched" && validation.params.waitForResponse) {
          result = await waitForChildConversation(result, validation.params, {
            conversationUrl: null,
            sessionApiKey: null,
          });
        }
      }
    } catch (error) {
      result = failure(
        error instanceof Error ? error.message : String(error),
        "The launch request failed. Report the error to the user; retry only if the cause looks transient.",
      );
    }
  }

  await reportLaunchResult(parentConversationId, result).catch((error) => {
    console.warn(
      `[${LAUNCH_CHILD_CONVERSATION_TOOL_NAME}] Failed to report the launch result:`,
      error,
    );
  });
}
