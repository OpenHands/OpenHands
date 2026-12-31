import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import { RemoteWorkspace } from "@openhands/typescript-client/workspace/remote-workspace";
import { ConversationClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import { batchGetCloudConversations } from "#/api/cloud/conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import type { FileUploadSuccessResponse } from "#/api/open-hands.types";
import {
  buildWorkspaceUploadPath,
  getSafeUploadFileName,
  resolveConversationUploadWorkingDir,
} from "#/api/workspace-upload-path";

const FILE_UPLOAD_CONCURRENCY = 5;

function splitBaseAndExtension(fileName: string): { stem: string; ext: string } {
  const dotIndex = fileName.lastIndexOf(".");
  if (dotIndex <= 0) {
    return { stem: fileName, ext: "" };
  }
  return {
    stem: fileName.slice(0, dotIndex),
    ext: fileName.slice(dotIndex),
  };
}

function getUniqueUploadNames(files: File[]): string[] {
  const used = new Set<string>();
  return files.map((file) => {
    const safeName = getSafeUploadFileName(file.name);
    if (!used.has(safeName)) {
      used.add(safeName);
      return safeName;
    }
    const { stem, ext } = splitBaseAndExtension(safeName);
    let suffix = 1;
    let candidate = `${stem}-${suffix}${ext}`;
    while (used.has(candidate)) {
      suffix += 1;
      candidate = `${stem}-${suffix}${ext}`;
    }
    used.add(candidate);
    return candidate;
  });
}

export interface ConversationRuntimeContext {
  conversationUrl: string | null;
  sessionApiKey: string | null;
}

/**
 * Resolve the sandbox runtime URL + session key needed for file upload and
 * send-event calls. Cloud conversations only exist on the provisioned runtime,
 * not on the bundled local agent-server.
 */
export async function resolveConversationRuntime(
  conversationId: string,
  currentConversation?: AppConversation | null,
): Promise<ConversationRuntimeContext> {
  if (
    currentConversation?.id === conversationId &&
    currentConversation.conversation_url?.trim() &&
    currentConversation.session_api_key?.trim()
  ) {
    return {
      conversationUrl: currentConversation.conversation_url.trim(),
      sessionApiKey: currentConversation.session_api_key.trim(),
    };
  }

  if (getActiveBackend().backend.kind === "cloud") {
    const [conversation] = await batchGetCloudConversations([conversationId]);
    return {
      conversationUrl: conversation?.conversation_url?.trim() ?? null,
      sessionApiKey: conversation?.session_api_key?.trim() ?? null,
    };
  }

  return { conversationUrl: null, sessionApiKey: null };
}

function requireCloudRuntime(
  runtime: ConversationRuntimeContext,
): ConversationRuntimeContext & {
  conversationUrl: string;
  sessionApiKey: string;
} {
  if (!runtime.conversationUrl || !runtime.sessionApiKey) {
    throw new Error(
      "Conversation sandbox is still starting. Wait for it to finish, then try again.",
    );
  }
  return {
    conversationUrl: runtime.conversationUrl,
    sessionApiKey: runtime.sessionApiKey,
  };
}

/**
 * Upload attachments into the conversation workspace. Local conversations use
 * the bundled agent-server; cloud conversations target the provisioned runtime.
 */
export async function uploadFilesToConversation(
  conversationId: string,
  files: File[],
  currentConversation?: AppConversation | null,
): Promise<FileUploadSuccessResponse> {
  const environment = getActiveBackend();
  const runtime = await resolveConversationRuntime(
    conversationId,
    currentConversation,
  );
  assertActiveEnvironment(environment);
  const isCloud = environment.backend.kind === "cloud";

  const sessionApiKey =
    currentConversation?.id === conversationId
      ? (currentConversation.session_api_key ?? runtime.sessionApiKey)
      : runtime.sessionApiKey;
  const conversationUrl =
    currentConversation?.id === conversationId
      ? (currentConversation.conversation_url ?? runtime.conversationUrl)
      : runtime.conversationUrl;

  if (isCloud) {
    const cloudRuntime = requireCloudRuntime({
      conversationUrl,
      sessionApiKey,
    });
    const conversation = await new ConversationClient(
      getAgentServerClientOptions({ conversationId, ...cloudRuntime }),
    ).getConversation(conversationId);
    assertActiveEnvironment(environment);
    const workspace = conversation.workspace;
    if (
      !workspace ||
      typeof workspace !== "object" ||
      !("working_dir" in workspace) ||
      typeof workspace.working_dir !== "string" ||
      !workspace.working_dir.trim()
    ) {
      throw new Error("Conversation workspace is unavailable.");
    }
    return uploadFilesToRuntime({
      conversationId,
      files,
      workingDir: workspace.working_dir,
      conversationUrl: cloudRuntime.conversationUrl,
      sessionApiKey: cloudRuntime.sessionApiKey,
    });
  }

  const workingDir = await resolveConversationUploadWorkingDir(
    conversationId,
    currentConversation,
  );
  assertActiveEnvironment(environment);
  return uploadFilesToRuntime({
    conversationId,
    files,
    workingDir,
    conversationUrl,
    sessionApiKey,
  });
}

async function uploadFilesToRuntime(options: {
  conversationId: string;
  files: File[];
  workingDir: string;
  conversationUrl: string | null;
  sessionApiKey: string | null;
}): Promise<FileUploadSuccessResponse> {
  const { files, workingDir, conversationUrl, sessionApiKey } = options;
  const environment = getActiveBackend();
  const workspace = new RemoteWorkspace(
    getAgentServerClientOptions({
      conversationId: options.conversationId,
      conversationUrl,
      sessionApiKey,
      workingDir,
    }),
  );

  const uniqueNames = getUniqueUploadNames(files);
  const uploadFile = async (file: File, targetName: string) => {
    try {
      // @spec WUP-001 — Build an absolute upload path that's anchored against
      // the agent-server's home dir (when `workingDir` is relative) instead
      // of the filesystem root. Without this, default conversations whose
      // working_dir is `workspace/project/<hex>` (relative) land at
      // `/workspace/project/<hex>/...` on the agent-server, which on macOS
      // and fresh containers is a read-only mount.
      const uploadPath = await buildWorkspaceUploadPath(targetName, workingDir, {
        conversationUrl,
        sessionApiKey,
      });
      assertActiveEnvironment(environment);
      await workspace.fileUpload(file, uploadPath);
      return { uploadedFile: targetName, skippedFile: null };
    } catch (error) {
      return {
        uploadedFile: null,
        skippedFile: {
          name: targetName,
          reason: error instanceof Error ? error.message : "Upload failed",
        },
      };
    }
  };

  const results: Awaited<ReturnType<typeof uploadFile>>[] = [];
  for (let index = 0; index < files.length; index += FILE_UPLOAD_CONCURRENCY) {
    const batch = files.slice(index, index + FILE_UPLOAD_CONCURRENCY);
    results.push(
      ...(await Promise.all(
        batch.map((file, offset) =>
          uploadFile(file, uniqueNames[index + offset]),
        ),
      )),
    );
  }

  return {
    uploaded_files: results.flatMap((result) =>
      result.uploadedFile ? [result.uploadedFile] : [],
    ),
    skipped_files: results.flatMap((result) =>
      result.skippedFile ? [result.skippedFile] : [],
    ),
  };
}
