import { RemoteWorkspace } from "@openhands/typescript-client/workspace/remote-workspace";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";

export interface WorkspaceFileSource {
  conversationId: string;
  /** The conversation's sandbox address and key; null on a local backend. */
  conversationUrl: string | null;
  sessionApiKey: string | null;
  /** Absolute path of the file in the sandbox. */
  path: string;
}

/**
 * Download a workspace file's exact bytes from the conversation's sandbox,
 * over the same direct connection attachments are uploaded through. Unlike
 * the text read, nothing decodes the body on the way, so binary files arrive
 * intact.
 */
export async function downloadWorkspaceFile({
  conversationId,
  conversationUrl,
  sessionApiKey,
  path,
}: WorkspaceFileSource): Promise<Blob> {
  const workspace = new RemoteWorkspace(
    getAgentServerClientOptions({
      conversationId,
      conversationUrl,
      sessionApiKey,
    }),
  );
  const { content } = await workspace.fileDownload(path);
  return content instanceof Blob ? content : new Blob([content]);
}
