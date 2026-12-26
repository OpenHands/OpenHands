import { QueryClient } from "@tanstack/react-query";
import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import { resumeCloudSandbox } from "#/api/cloud/conversation-service.api";
import { batchGetCloudSandboxes } from "#/api/cloud/sandbox-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import type { CreateConversationVariables } from "#/hooks/mutation/use-create-conversation";
import i18n, { OPENHANDS_I18N_NAMESPACE } from "#/i18n";
import type {
  CanvasExtensionConversationHost,
  CanvasExtensionDispose,
} from "#/types/canvas-extension";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import {
  isMissingSandboxStatus,
  isRuntimeUnavailableSandboxStatus,
} from "#/utils/conversation-archive-status";
import { getGitPath } from "#/utils/get-git-path";
import { sendMessageWithAttachments } from "#/utils/send-message-with-attachments";
import { watchConversation } from "./canvas-extension-conversation-watch";

const START_TASK_POLL_MS = 2_000;
const START_TASK_MAX_FAILURES = 3;

const WAKE_POLL_MS = 2_000;
const WAKE_TIMEOUT_MS = 180_000;
const WAKE_MAX_FAILURES = 3;

/** Resolves with `task-<id>` while a Cloud sandbox is still starting. */
type CanvasExtensionCreateConversation = (
  variables: CreateConversationVariables,
) => Promise<{ conversation_id: string; task_id?: string }>;

type CanvasExtensionDeleteConversation = (
  conversationId: string,
) => Promise<void>;

/** Both backends' batch lookups refuse 100 or more ids. */
const MAX_EXISTS_IDS = 99;

function requireConversationId(conversationId: unknown): string {
  if (typeof conversationId !== "string" || !conversationId.trim()) {
    throw new Error("A conversation id is required.");
  }
  return conversationId;
}

function toWorkspacePath(
  conversation: AppConversation,
  isCloud: boolean,
  path: string,
): string | null {
  const absolute = /^(?:\/|[A-Za-z]:)/;
  let relative = path.replace(/\\/g, "/");
  if (absolute.test(relative)) {
    // A local conversation has no working dir until its runtime reports one.
    const workingDir = conversation.workspace?.working_dir?.trim();
    if (!isCloud && !workingDir) return null;
    let root = getGitPath(conversation.selected_repository, workingDir);
    // Same anchor as the cloud Files tab: the runtime needs an absolute path.
    if (isCloud && !root.startsWith("/")) root = `/${root}`;
    root = root.replace(/\\/g, "/").replace(/\/+$/, "");
    if (!relative.startsWith(`${root}/`)) return null;
    relative = relative.slice(root.length + 1);
  }
  if (relative.includes("\0") || absolute.test(relative)) return null;
  const segments = relative
    .split("/")
    .filter((segment) => segment && segment !== ".");
  if (!segments.length || segments.includes("..")) return null;
  return segments.join("/");
}

const delay = (ms: number) =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

/** Calls reject once `environment` is no longer active or the App is deactivated. */
export function createCanvasExtensionConversationHost({
  extensionName,
  environment,
  createConversation,
  deleteConversation,
}: {
  extensionName: string;
  environment: ResolvedActiveBackend;
  createConversation: CanvasExtensionCreateConversation;
  deleteConversation: CanvasExtensionDeleteConversation;
}): {
  conversation: CanvasExtensionConversationHost;
  dispose: () => void;
} {
  const isCloud = environment.backend.kind === "cloud";
  let disposed = false;
  const watches = new Set<CanvasExtensionDispose>();
  const wakesInFlight = new Map<string, Promise<void>>();
  // A separate client, so `watch` never touches the open chat's cached history.
  const historyClient = new QueryClient();

  const assertUsable = () => {
    if (disposed) {
      throw new Error(`App ${extensionName} is no longer active.`);
    }
    assertActiveEnvironment(environment);
  };

  const getConversation = async (
    conversationId: unknown,
  ): Promise<AppConversation> => {
    const id = requireConversationId(conversationId);
    assertUsable();
    const [conversation] =
      await AgentServerConversationService.batchGetAppConversations([id]);
    assertUsable();
    if (!conversation) {
      throw new Error(`Conversation "${id}" was not found.`);
    }
    return conversation;
  };

  const waitForStartTask = async (taskId: string): Promise<string> => {
    let failures = 0;
    for (;;) {
      await delay(START_TASK_POLL_MS);
      assertUsable();
      let task;
      try {
        task = await AgentServerConversationService.getStartTask(taskId);
        failures = 0;
      } catch (error) {
        failures += 1;
        if (failures >= START_TASK_MAX_FAILURES) throw error;
        continue;
      }
      assertUsable();
      if (!task)
        throw new Error(`Conversation start task "${taskId}" was not found.`);
      if (task.status === "ERROR") {
        throw new Error(task.detail || "The conversation failed to start.");
      }
      if (task.status === "READY" && task.app_conversation_id) {
        return task.app_conversation_id;
      }
    }
  };

  const start = async (options: { message: string } | undefined) => {
    const message = (options as { message?: unknown } | undefined)?.message;
    if (typeof message !== "string" || !message.trim()) {
      throw new Error("A conversation needs a first message with some text.");
    }
    assertUsable();
    const created = await createConversation({
      query: message.trim(),
      entryPoint: "canvas_extension",
    });
    assertUsable();
    const conversationId = created.conversation_id.startsWith("task-")
      ? await waitForStartTask(
          created.task_id ?? created.conversation_id.slice("task-".length),
        )
      : created.conversation_id;
    return { conversationId };
  };

  const wakeConversation = async (id: string) => {
    const deadline = Date.now() + WAKE_TIMEOUT_MS;
    let resumed = false;
    let failures = 0;
    for (;;) {
      assertUsable();
      // `undefined`: this check failed and is tried again.
      let conversation: AppConversation | null | undefined;
      try {
        [conversation] =
          await AgentServerConversationService.batchGetAppConversations([id]);
        assertUsable();
        if (
          conversation?.sandbox_status === "PAUSED" &&
          !resumed &&
          isCloud &&
          conversation.sandbox_id
        ) {
          await resumeCloudSandbox(
            conversation.sandbox_id,
            () => !disposed && Date.now() < deadline,
          );
          resumed = true;
        }
        failures = 0;
      } catch (error) {
        assertUsable();
        failures += 1;
        if (failures >= WAKE_MAX_FAILURES) throw error;
        conversation = undefined;
      }
      assertUsable();
      if (conversation === null) {
        throw new Error(`Conversation "${id}" was not found.`);
      }
      if (conversation) {
        const status = conversation.sandbox_status;
        if (isMissingSandboxStatus(status)) {
          throw new Error(
            `Conversation "${conversation.id}" cannot be woken: its sandbox is gone.`,
          );
        }
        if (isRuntimeUnavailableSandboxStatus(status)) {
          throw new Error(
            `Conversation "${conversation.id}" cannot be woken: its sandbox failed.`,
          );
        }
        if (status === "PAUSED" && !resumed) {
          throw new Error(
            `Conversation "${conversation.id}" cannot be woken on this backend.`,
          );
        }
        if (
          status !== "PAUSED" &&
          status !== "STARTING" &&
          conversation.conversation_url
        ) {
          return;
        }
      }
      if (Date.now() >= deadline) {
        throw new Error(`Conversation "${id}" did not start in time.`);
      }
      await delay(WAKE_POLL_MS);
    }
  };

  const wake = async (conversationId: unknown): Promise<void> => {
    const id = requireConversationId(conversationId);
    assertUsable();
    const inFlight = wakesInFlight.get(id);
    if (inFlight) return inFlight;
    const request = wakeConversation(id).finally(() =>
      wakesInFlight.delete(id),
    );
    wakesInFlight.set(id, request);
    return request;
  };

  const watch: CanvasExtensionConversationHost["watch"] = (
    conversationId,
    listener,
  ) => {
    const id = requireConversationId(conversationId);
    if (typeof listener !== "function") {
      throw new Error("watch needs a listener function.");
    }
    assertUsable();
    const stop = watchConversation({
      conversationId: id,
      listener,
      environment,
      assertUsable,
      historyClient,
      getWorkspacePath: (conversation, path) =>
        toWorkspacePath(conversation, isCloud, path),
    });
    const dispose = () => {
      watches.delete(dispose);
      stop();
    };
    watches.add(dispose);
    return dispose;
  };

  return {
    conversation: {
      start,
      delete: async (conversationId) => {
        const id = requireConversationId(conversationId);
        assertUsable();
        const [found] =
          await AgentServerConversationService.batchGetAppConversations([id]);
        assertUsable();
        if (found) await deleteConversation(found.id);
      },
      exists: async (conversationIds) => {
        if (
          !Array.isArray(conversationIds) ||
          conversationIds.length > MAX_EXISTS_IDS
        ) {
          throw new Error(
            `conversation.exists takes a list of at most ${MAX_EXISTS_IDS} conversation ids.`,
          );
        }
        const ids = conversationIds.map(requireConversationId);
        assertUsable();
        if (ids.length === 0) return [];
        const found =
          await AgentServerConversationService.batchGetAppConversations(ids);
        assertUsable();
        return ids.filter((_, index) => Boolean(found[index]));
      },
      watch,
      wake,
      getPreviewUrls: async (conversationId) => {
        const conversation = await getConversation(conversationId);
        // A local Agent Server exposes no URLs for the agent's apps.
        if (!isCloud || !conversation.sandbox_id) return [];
        const [sandbox] = await batchGetCloudSandboxes([
          conversation.sandbox_id,
        ]);
        assertUsable();
        return (sandbox?.exposed_urls ?? [])
          .filter((exposed) => /^WORKER_\d+$/.test(exposed.name))
          .map(({ name, url }) => ({ name, url }));
      },
      send: async (conversationId, text) => {
        if (typeof text !== "string" || !text.trim()) {
          throw new Error("A message needs some text.");
        }
        const conversation = await getConversation(conversationId);
        // The chat composer is hidden for these conversations too.
        if (isRuntimeUnavailableSandboxStatus(conversation.sandbox_status)) {
          const reason = isMissingSandboxStatus(conversation.sandbox_status)
            ? "is gone"
            : "failed";
          throw new Error(
            `Conversation "${conversation.id}" is read-only: its sandbox ${reason}.`,
          );
        }
        await sendMessageWithAttachments({
          conversationId: conversation.id,
          content: text,
          images: [],
          files: [],
          imagesMarkedUploadAsFile: [],
          t: i18n.getFixedT(null, OPENHANDS_I18N_NAMESPACE),
        });
      },
    },
    dispose: () => {
      disposed = true;
      wakesInFlight.clear();
      for (const stop of [...watches]) stop();
      historyClient.clear();
    },
  };
}
