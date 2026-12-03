import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import {
  listCloudConversationFiles,
  readCloudConversationFile,
} from "#/api/cloud/conversation-service.api";
import { batchGetCloudSandboxes } from "#/api/cloud/sandbox-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import AgentServerRuntimeService from "#/api/runtime-service/agent-server-runtime-service";
import i18n, { OPENHANDS_I18N_NAMESPACE } from "#/i18n";
import type {
  CanvasExtensionConversationHost,
  CanvasExtensionWorkspaceEntry,
  CanvasExtensionWorkspaceHost,
} from "#/types/canvas-extension";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import { isRuntimeUnavailableSandboxStatus } from "#/utils/conversation-archive-status";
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
}: {
  extensionName: string;
  environment: ResolvedActiveBackend;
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

  return {
    conversation: {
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
    },
  };
}
