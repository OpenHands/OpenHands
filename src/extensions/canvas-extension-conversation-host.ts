import { QueryClient } from "@tanstack/react-query";
import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import {
  listCloudConversationFiles,
  readCloudConversationFile,
  resumeCloudSandbox,
} from "#/api/cloud/conversation-service.api";
import { batchGetCloudSandboxes } from "#/api/cloud/sandbox-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import AgentServerRuntimeService from "#/api/runtime-service/agent-server-runtime-service";
import type { CreateConversationVariables } from "#/hooks/mutation/use-create-conversation";
import i18n, { OPENHANDS_I18N_NAMESPACE } from "#/i18n";
import type {
  CanvasExtensionConversationHost,
  CanvasExtensionDispose,
  CanvasExtensionWorkspaceEntry,
  CanvasExtensionWorkspaceHost,
} from "#/types/canvas-extension";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import {
  isMissingSandboxStatus,
  isRuntimeUnavailableSandboxStatus,
} from "#/utils/conversation-archive-status";
import { getGitPath } from "#/utils/get-git-path";
import { sendMessageWithAttachments } from "#/utils/send-message-with-attachments";
import {
  buildWindowsWorkspaceFileListCommand,
  buildWorkspaceFileListCommand,
  DEFAULT_FILE_DISCOVERY,
  isWindowsWorkingDir,
  parseWindowsWorkspaceFileList,
  parseWorkspaceFileList,
} from "#/utils/workspace-file-discovery";
import { watchConversation } from "./canvas-extension-conversation-watch";

/**
 * `workspace.list` runs the Files tab's recursive listing on the runtime, and a
 * flood of those requests can overload it. Identical calls in flight share one
 * request, and each conversation gets at most this many requests per window;
 * calls past the limit reject.
 */
const LIST_REQUESTS_PER_WINDOW = 5;
const LIST_WINDOW_MS = 1000;

const SANDBOX_STARTING_MESSAGE =
  "Conversation sandbox is still starting. Wait for it to finish, then try again.";

/** How often `start` checks a Cloud start task until its conversation exists. */
const START_TASK_POLL_MS = 2_000;
/** Consecutive failed start-task checks before `start` gives up. */
const START_TASK_MAX_FAILURES = 3;

/** How often `wake` checks a resuming sandbox, and how long it waits in all. */
const WAKE_POLL_MS = 2_000;
const WAKE_TIMEOUT_MS = 180_000;
/** Consecutive failed checks before `wake` gives up. */
const WAKE_MAX_FAILURES = 3;

/**
 * Creates a conversation as New Chat does (`useCreateConversation`); resolves
 * with its id, or `task-<id>` while a Cloud sandbox is still starting.
 */
export type CanvasExtensionCreateConversation = (
  variables: CreateConversationVariables,
) => Promise<{ conversation_id: string; task_id?: string }>;

/** Deletes a conversation as the conversation list does (`useDeleteConversation`). */
export type CanvasExtensionDeleteConversation = (
  conversationId: string,
) => Promise<void>;

/**
 * The most ids `conversation.exists` takes in one call: the Agent Server's and the
 * Cloud app server's batch lookups both refuse 100 or more.
 */
const MAX_EXISTS_IDS = 99;

/**
 * Normalizes a workspace-relative path to `a/b/c` ("" for the root). Rejects
 * absolute paths and `..` segments before any request is made.
 */
function toRelativePath(path: unknown): string {
  if (
    typeof path !== "string" ||
    path.includes("\0") ||
    /^(?:[\\/]|[A-Za-z]:)/.test(path)
  ) {
    throw new Error(
      `Workspace path "${String(path)}" must be relative to the workspace root.`,
    );
  }
  const segments = path
    .split(/[\\/]/)
    .filter((segment) => segment && segment !== ".");
  if (segments.includes("..")) {
    throw new Error(`Workspace path "${path}" must stay inside the workspace.`);
  }
  return segments.join("/");
}

function requireConversationId(conversationId: unknown): string {
  if (typeof conversationId !== "string" || !conversationId.trim()) {
    throw new Error("A conversation id is required.");
  }
  return conversationId;
}

function toFilePath(path: unknown): string {
  const relativePath = toRelativePath(path);
  if (!relativePath) throw new Error("A workspace file path is required.");
  return relativePath;
}

/** The directory the Files tab lists, with no trailing separator. */
function getWorkspaceRoot(
  conversation: AppConversation,
  isCloud: boolean,
): string {
  const workingDir = conversation.workspace?.working_dir?.trim();
  let root: string;
  if (isCloud) {
    // Same anchor as the cloud Files tab: the runtime needs an absolute path.
    const gitPath = getGitPath(conversation.selected_repository, workingDir);
    root = gitPath.startsWith("/") ? gitPath : `/${gitPath}`;
  } else if (workingDir) {
    root = workingDir;
  } else {
    throw new Error(
      `Conversation "${conversation.id}" has no workspace directory yet.`,
    );
  }
  return root.replace(/[\\/]+$/, "");
}

function joinWorkspacePath(root: string, relativePath: string): string {
  return relativePath ? `${root}/${relativePath}` : root;
}

/** An action's path relative to the workspace root, or null outside it. */
function toWorkspacePath(
  conversation: AppConversation,
  isCloud: boolean,
  path: string,
): string | null {
  const normalized = path.replace(/\\/g, "/");
  let relative = normalized;
  if (/^(?:\/|[A-Za-z]:)/.test(normalized)) {
    let root: string;
    try {
      root = getWorkspaceRoot(conversation, isCloud).replace(/\\/g, "/");
    } catch {
      return null;
    }
    if (!normalized.startsWith(`${root}/`)) return null;
    relative = normalized.slice(root.length + 1);
  }
  try {
    return toRelativePath(relative) || null;
  } catch {
    return null;
  }
}

const delay = (ms: number) =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });

/** Collapses a recursive file listing into the directory's direct children. */
function toDirectoryEntries(
  directory: string,
  files: string[],
): CanvasExtensionWorkspaceEntry[] {
  const children = new Map<string, boolean>();
  for (const file of files) {
    const [name, ...rest] = file
      .split("/")
      .filter((segment) => segment && segment !== ".");
    if (name) children.set(name, children.get(name) || rest.length > 0);
  }
  return Array.from(children, ([name, isDirectory]) => ({
    path: directory ? `${directory}/${name}` : name,
    name,
    isDirectory,
  })).sort((left, right) => left.name.localeCompare(right.name));
}

/**
 * Builds the conversation and workspace members of an App's host. Every call
 * runs against the backend the App was activated for (`environment`) and
 * rejects once that backend is no longer active or the App is deactivated.
 */
export function createCanvasExtensionConversationHost({
  extensionName,
  environment,
  createConversation,
  deleteConversation,
}: {
  extensionName: string;
  environment: ResolvedActiveBackend;
  /** Absent: the App gets no `conversation.start`. */
  createConversation?: CanvasExtensionCreateConversation;
  /** Absent: the App gets no `conversation.delete`. */
  deleteConversation?: CanvasExtensionDeleteConversation;
}): {
  conversation: CanvasExtensionConversationHost;
  workspace: CanvasExtensionWorkspaceHost;
  dispose: () => void;
} {
  const isCloud = environment.backend.kind === "cloud";
  let disposed = false;
  const listsInFlight = new Map<
    string,
    Promise<CanvasExtensionWorkspaceEntry[]>
  >();
  const listRequestTimes = new Map<string, number[]>();
  const watches = new Set<CanvasExtensionDispose>();
  const wakesInFlight = new Map<string, Promise<void>>();
  // `watch` reads history through the chat's query options, but into a
  // client of its own so the open chat's cache is never touched.
  const historyClient = new QueryClient();

  /** Counts one `workspace.list` request against `id`'s budget. */
  const takeListRequest = (id: string) => {
    const now = Date.now();
    const recent = (listRequestTimes.get(id) ?? []).filter(
      (time) => now - time < LIST_WINDOW_MS,
    );
    if (recent.length >= LIST_REQUESTS_PER_WINDOW) {
      throw new Error(
        `workspace.list allows ${LIST_REQUESTS_PER_WINDOW} requests per second per conversation. Try again shortly.`,
      );
    }
    listRequestTimes.set(id, [...recent, now]);
  };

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

  const listFiles = async (
    conversation: AppConversation,
    directory: string,
  ): Promise<string[]> => {
    const absoluteDirectory = joinWorkspacePath(
      getWorkspaceRoot(conversation, isCloud),
      directory,
    );
    if (isCloud) {
      return listCloudConversationFiles(conversation.id, absoluteDirectory);
    }
    const onWindowsHost = isWindowsWorkingDir(absoluteDirectory);
    const result = await AgentServerRuntimeService.executeCommand(
      conversation.conversation_url,
      conversation.session_api_key,
      onWindowsHost
        ? buildWindowsWorkspaceFileListCommand(
            DEFAULT_FILE_DISCOVERY,
            absoluteDirectory,
          )
        : buildWorkspaceFileListCommand(DEFAULT_FILE_DISCOVERY),
      absoluteDirectory,
      30,
      conversation.id,
    );
    if (result.exit_code !== 0) {
      throw new Error(result.stderr.trim() || "Failed to list workspace files");
    }
    return (
      onWindowsHost
        ? parseWindowsWorkspaceFileList(
            result.stdout,
            absoluteDirectory,
            DEFAULT_FILE_DISCOVERY,
          )
        : parseWorkspaceFileList(result.stdout, DEFAULT_FILE_DISCOVERY.maxFiles)
    ).paths;
  };

  const readBytes = async (conversationId: string, path: string) => {
    const relativePath = toFilePath(path);
    const conversation = await getConversation(conversationId);
    if (isCloud && !conversation.conversation_url) {
      throw new Error(SANDBOX_STARTING_MESSAGE);
    }
    const bytes = await AgentServerRuntimeService.downloadFile(
      conversation.conversation_url,
      conversation.session_api_key,
      joinWorkspacePath(getWorkspaceRoot(conversation, isCloud), relativePath),
    );
    assertUsable();
    return bytes;
  };

  /** Waits for a Cloud start task to become a conversation, as the chat route does. */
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

  const start = async (
    create: CanvasExtensionCreateConversation,
    options: { message: string } | undefined,
  ) => {
    const message = (options as { message?: unknown } | undefined)?.message;
    if (typeof message !== "string" || !message.trim()) {
      throw new Error("A conversation needs a first message with some text.");
    }
    assertUsable();
    const created = await create({
      query: message.trim(),
      entryPoint: "canvas_extension",
      beforeCreate: assertUsable,
    });
    assertUsable();
    const conversationId = created.conversation_id.startsWith("task-")
      ? await waitForStartTask(
          created.task_id ?? created.conversation_id.slice("task-".length),
        )
      : created.conversation_id;
    return { conversationId };
  };

  /** Resumes a paused Cloud sandbox once, then waits until it runs. */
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
          await resumeCloudSandbox(conversation.sandbox_id);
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
      ...(createConversation
        ? {
            start: (options: { message: string }) =>
              start(createConversation, options),
          }
        : {}),
      ...(deleteConversation
        ? {
            delete: async (conversationId: string) => {
              const id = requireConversationId(conversationId);
              assertUsable();
              const [found] =
                await AgentServerConversationService.batchGetAppConversations([
                  id,
                ]);
              assertUsable();
              if (found) await deleteConversation(id);
            },
          }
        : {}),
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
        // A local Agent Server runs the agent's apps on the user's machine
        // and exposes no URLs for them.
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
          throw new Error(
            `Conversation "${conversation.id}" is read-only: its sandbox is gone.`,
          );
        }
        await sendMessageWithAttachments({
          conversationId: conversation.id,
          content: text,
          images: [],
          files: [],
          imagesMarkedUploadAsFile: [],
          t: i18n.getFixedT(null, OPENHANDS_I18N_NAMESPACE),
          beforeSend: assertUsable,
        });
      },
    },
    workspace: {
      list: async (conversationId, path = "") => {
        requireConversationId(conversationId);
        const directory = toRelativePath(path);
        assertUsable();
        const key = JSON.stringify([conversationId, directory]);
        const inFlight = listsInFlight.get(key);
        if (inFlight) return inFlight;

        takeListRequest(conversationId);

        const request = (async () => {
          const conversation = await getConversation(conversationId);
          // The backend accepts several spellings of one id: count each
          // listing against the id it resolved to as well.
          if (conversation.id !== conversationId) {
            takeListRequest(conversation.id);
          }
          const files = await listFiles(conversation, directory);
          assertUsable();
          return toDirectoryEntries(directory, files);
        })().finally(() => listsInFlight.delete(key));
        listsInFlight.set(key, request);
        return request;
      },
      readText: async (conversationId, path) => {
        if (!isCloud) {
          return new TextDecoder().decode(
            await readBytes(conversationId, path),
          );
        }
        const relativePath = toFilePath(path);
        const conversation = await getConversation(conversationId);
        const text = await readCloudConversationFile(
          conversation.id,
          joinWorkspacePath(getWorkspaceRoot(conversation, true), relativePath),
        );
        assertUsable();
        return text;
      },
      readBytes,
    },
    dispose: () => {
      disposed = true;
      listsInFlight.clear();
      listRequestTimes.clear();
      wakesInFlight.clear();
      for (const stop of [...watches]) stop();
      historyClient.clear();
    },
  };
}
