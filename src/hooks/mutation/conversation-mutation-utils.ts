import { useEventStore } from "#/stores/use-event-store";
import {
  sessionActivityKey,
  useSessionActivityStore,
} from "#/stores/session-activity-store";
import { QueryClient } from "@tanstack/react-query";
import {
  AgentServerClient,
  ConversationClient,
} from "@openhands/typescript-client/clients";
import type { StartGoalRequest } from "@openhands/typescript-client";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import {
  pauseCloudSandbox,
  resumeCloudSandbox,
} from "#/api/cloud/conversation-service.api";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import {
  buildCustomSecrets,
  type CustomSecretInput,
} from "#/api/agent-server-adapter";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";

type ExecutionStatusValue = AppConversation["execution_status"];

const fetchConversationData = async (
  conversationId: string,
): Promise<{
  conversationUrl: string | null;
  sessionApiKey: string | null;
  sandboxId: string | null;
}> => {
  const conversations =
    await AgentServerConversationService.batchGetAppConversations([
      conversationId,
    ]);

  const appConversation = conversations[0];
  if (!appConversation) {
    throw new Error(`V1 conversation not found: ${conversationId}`);
  }

  return {
    conversationUrl: appConversation.conversation_url,
    sessionApiKey: appConversation.session_api_key,
    sandboxId: appConversation.sandbox_id,
  };
};

/**
 * Stop the agent's current run without touching its runtime. Uses /interrupt
 * rather than /pause so in-flight LLM requests are cancelled immediately. On
 * cloud the sandbox keeps running, so Resume can continue the same session.
 */
export const interruptConversation = async (conversationId: string) => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  return new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).interruptConversation(conversationId);
};

// TODO: use ConversationClient.removeQueuedMessage / sendQueuedMessageNow
// once an agent server release with queued messages
// (OpenHands/software-agent-sdk#7596) is out.
const queuedMessagePath = (conversationId: string, queuedMessageId: string) =>
  `/api/conversations/${encodeURIComponent(conversationId)}/queued_messages/${encodeURIComponent(queuedMessageId)}`;

/** Take a queued message back before its turn comes. */
export const removeQueuedMessage = async (
  conversationId: string,
  queuedMessageId: string,
) => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  const client = new AgentServerClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  );
  try {
    await client.delete(queuedMessagePath(conversationId, queuedMessageId));
  } finally {
    client.close();
  }
};

/** Send a queued message into the running turn now (steer). */
export const sendQueuedMessageNow = async (
  conversationId: string,
  queuedMessageId: string,
) => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  const client = new AgentServerClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  );
  try {
    await client.post(
      `${queuedMessagePath(conversationId, queuedMessageId)}/send_now`,
    );
  } finally {
    client.close();
  }
};

/**
 * Stop a conversation's runtime.
 * - Cloud mode: Pauses the sandbox.
 * - Local mode: Interrupts the agent (the local agent server keeps running).
 */
export const pauseConversation = async (conversationId: string) => {
  if (getActiveBackend().backend.kind === "cloud") {
    const { sandboxId } = await fetchConversationData(conversationId);
    if (!sandboxId) {
      throw new Error(
        `Cannot stop runtime: cloud conversation ${conversationId} has no sandbox_id.`,
      );
    }
    await pauseCloudSandbox(sandboxId);
    return { success: true };
  }

  return interruptConversation(conversationId);
};

/**
 * Ask the agent a side question on a V1 conversation
 */
export const askAgent = async (
  conversationId: string,
  question: string,
): Promise<{ response: string }> => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  return new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).askAgent(conversationId, question);
};

/**
 * Start a `/goal` loop on a V1 conversation. The agent server drives the agent
 * toward the objective, judging completion after each run until it is done or
 * `max_iterations` is reached, streaming progress as goal
 * ConversationStateUpdateEvents over the conversation's event stream.
 */
export const startGoal = async (
  conversationId: string,
  request: StartGoalRequest,
): Promise<void> => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  await new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).startGoal(conversationId, request);
};

/**
 * Stop the active `/goal` loop. The backend only cancels the background loop
 * (recording an `interrupted` status so {@link resumeGoal} can continue it) and
 * deliberately leaves the in-flight agent turn running, so callers should also
 * interrupt the conversation (e.g. `pauseConversation`) to actually halt it.
 */
export const stopGoal = async (conversationId: string): Promise<void> => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  await new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).stopGoal(conversationId);
};

/** Resume the last interrupted `/goal` loop in this conversation. */
export const resumeGoal = async (conversationId: string): Promise<void> => {
  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  await new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).resumeGoal(conversationId);
};

/**
 * Hand saved secrets to a running conversation. Conversations receive their
 * secrets once at start, so a secret saved mid-conversation is otherwise
 * invisible to the agent. Secrets ride as LookupSecrets, never as values.
 * Cloud resolves secrets server-side, so this is local-only.
 */
export const updateConversationSecrets = async (
  conversationId: string,
  customSecrets: CustomSecretInput[],
): Promise<void> => {
  if (getActiveBackend().backend.kind === "cloud") return;
  const secrets = buildCustomSecrets(customSecrets);
  if (!secrets) return;

  const { conversationUrl, sessionApiKey } =
    await fetchConversationData(conversationId);
  await new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).updateSecrets(conversationId, { secrets });
};

/**
 * Resume a conversation.
 * - Cloud mode with a paused/starting sandbox: the runtime has no URL until the
 *   sandbox is RUNNING, so there is nothing to call; wake the sandbox instead
 *   (mirrors `pauseConversation`). The status poll picks up the transition.
 * - Otherwise: resume the agent through the conversation's runtime.
 */
export const resumeConversation = async (conversationId: string) => {
  const { backend, orgId } = getActiveBackend();
  const { conversationUrl, sessionApiKey, sandboxId } =
    await fetchConversationData(conversationId);

  if (!conversationUrl && backend.kind === "cloud") {
    if (!sandboxId) {
      throw new Error(
        `Cannot resume: cloud conversation ${conversationId} has no sandbox_id.`,
      );
    }
    const key = sessionActivityKey(backend.id, orgId, conversationId);
    const history = useEventStore.getState();
    useSessionActivityStore
      .getState()
      .begin(
        key,
        "resume",
        history.loadedConversationId === conversationId
          ? history.uiEvents.at(-1)?.id
          : undefined,
      );
    try {
      await resumeCloudSandbox(sandboxId);
    } catch (error) {
      useSessionActivityStore.getState().observe(key, "ERROR");
      throw error;
    }
    return { success: true };
  }

  return new ConversationClient(
    getAgentServerClientOptions({ conversationUrl, sessionApiKey }),
  ).runConversation(conversationId);
};

/**
 * Patch arbitrary fields on a cached AppConversation in both the single-item
 * and paginated list query caches.  Prefer this over the narrower
 * `updateConversationExecutionStatusInCache` when you need to update more than
 * one field atomically (e.g. `execution_status` + `sandbox_status` together).
 */
export const patchConversationInCache = (
  queryClient: QueryClient,
  conversationId: string,
  patch: Partial<AppConversation>,
): void => {
  // useUserConversation stores data under a 5-part key that includes the active
  // backend id and org id. Use setQueriesData with prefix matching so the
  // update reaches whichever (backend, org) variant is currently mounted.
  queryClient.setQueriesData<AppConversation | null>(
    { queryKey: ["user", "conversation", conversationId] },
    (oldData) => (oldData ? { ...oldData, ...patch } : oldData),
  );

  queryClient.setQueriesData<{
    pages: Array<{ items: AppConversation[] }>;
  }>({ queryKey: ["user", "conversations"] }, (oldData) => {
    if (!oldData) return oldData;
    return {
      ...oldData,
      pages: oldData.pages.map((page) => ({
        ...page,
        items: page.items.map((conv) =>
          conv.id === conversationId ? { ...conv, ...patch } : conv,
        ),
      })),
    };
  });
};

export const updateConversationExecutionStatusInCache = (
  queryClient: QueryClient,
  conversationId: string,
  execution_status: ExecutionStatusValue,
): void =>
  patchConversationInCache(queryClient, conversationId, { execution_status });

export const updateConversationLlmModelInCache = (
  queryClient: QueryClient,
  conversationId: string,
  llm_model: string,
): void => patchConversationInCache(queryClient, conversationId, { llm_model });

export const invalidateConversationQueries = (
  queryClient: QueryClient,
  conversationId: string,
): void => {
  queryClient.invalidateQueries({
    queryKey: ["user", "conversation", conversationId],
  });
  queryClient.invalidateQueries({ queryKey: ["user", "conversations"] });
  queryClient.invalidateQueries({
    queryKey: ["v1-batch-get-app-conversations"],
  });
  queryClient.invalidateQueries({ queryKey: ["unified", "vscode_url"] });
};
