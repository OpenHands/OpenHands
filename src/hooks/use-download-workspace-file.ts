import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { readCloudConversationFile } from "#/api/cloud/conversation-service.api";
import type { WorkspaceFileContent } from "#/hooks/query/use-workspace-file-content";
import {
  getWorkspaceSessionQueryOptions,
  joinWorkspaceUrl,
} from "#/hooks/query/use-workspace-session";
import { I18nKey } from "#/i18n/declaration";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { getPathBasename } from "#/utils/path-utils";
import { downloadBlob } from "#/utils/utils";
import {
  classifyHttpStatus,
  classifyWorkspaceFileError,
  guessWorkspaceFileMimeType,
  isKnownBinaryWorkspaceFile,
  isLikelyBinaryBuffer,
  resolveCloudWorkspaceFilePath,
  WorkspaceFileAccessError,
} from "#/utils/workspace-file-utils";

async function fetchWorkspaceFileBlob(
  staticUrl: string,
  path: string,
): Promise<Blob> {
  // Same cookie-authenticated request the viewer makes; `no-cache` makes the
  // browser revalidate so Refresh and agent edits are reflected (#17921).
  const response = await fetch(staticUrl, {
    credentials: "include",
    cache: "no-cache",
  });
  if (!response.ok) {
    throw new WorkspaceFileAccessError(
      classifyHttpStatus(response.status),
      `Failed to download ${path}: ${response.status}`,
      response.status,
    );
  }
  return response.blob();
}

function getDownloadFilename(path: string): string {
  return getPathBasename(path) || path.split("/").pop() || path;
}

/**
 * Save a Files tab file to the user's machine under its own file name.
 *
 * Local backends fetch the bytes from the workspace fileserver `staticUrl`,
 * so every kind (text, image, PDF, binary) downloads byte-for-byte. Cloud
 * backends only hand the file back as UTF-8 text through
 * `GET /api/v1/app-conversations/{id}/file` (the `data:` `staticUrl`), so the
 * blob is rebuilt from that text. Cloud binaries wait on OHE-3631; callers
 * should not offer the download for a Cloud file without decoded text.
 */
export function useDownloadWorkspaceFile() {
  const { t } = useTranslation("openhands");

  return useMutation({
    mutationFn: async (file: WorkspaceFileContent) => {
      const blob = file.staticUrl.startsWith("data:")
        ? new Blob([file.text ?? ""], {
            type: `${file.mimeType};charset=utf-8`,
          })
        : await fetchWorkspaceFileBlob(file.staticUrl, file.path);
      downloadBlob(blob, getDownloadFilename(file.path));
    },
    // The toast below is the only one for a failed download; without this the
    // global MutationCache handler adds a second, raw error toast.
    meta: { disableToast: true },
    onError: () => displayErrorToast(t(I18nKey.FILES$DOWNLOAD_ERROR)),
  });
}

export interface DownloadConversationWorkspaceFileParams {
  path: string;
  conversationId: string;
  conversationUrl?: string | null;
  sessionApiKey?: string | null;
  selectedRepository?: string | null;
  workingDir?: string | null;
  isCloud: boolean;
}

/**
 * On-demand, conversation-scoped workspace file download used directly from
 * agent replies. Reuses the same cookie-authenticated local fileserver session
 * and Cloud conversation-file endpoint as the Files tab, always revalidates so
 * rewritten files never serve stale cached bodies, and distinguishes missing
 * files (404) from access denials (401/403).
 */
export function useDownloadConversationWorkspaceFile() {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async ({
      path,
      conversationId,
      conversationUrl,
      sessionApiKey,
      selectedRepository,
      workingDir,
      isCloud,
    }: DownloadConversationWorkspaceFileParams) => {
      const filename = getDownloadFilename(path);

      if (isCloud) {
        if (isKnownBinaryWorkspaceFile(path)) {
          throw new WorkspaceFileAccessError(
            "binary_unsupported",
            `Binary download is not supported on Cloud for ${path}`,
          );
        }

        const absolutePath = resolveCloudWorkspaceFilePath(
          path,
          selectedRepository,
          workingDir,
        );
        const content = await readCloudConversationFile(
          conversationId,
          absolutePath,
        );
        const encoded = new TextEncoder().encode(content);
        if (isLikelyBinaryBuffer(encoded.buffer)) {
          throw new WorkspaceFileAccessError(
            "binary_unsupported",
            `Binary download is not supported on Cloud for ${path}`,
          );
        }

        const mimeType = guessWorkspaceFileMimeType(path);
        const blob = new Blob([content], {
          type: `${mimeType};charset=utf-8`,
        });
        downloadBlob(blob, filename);
        return;
      }

      const session = await queryClient.fetchQuery(
        getWorkspaceSessionQueryOptions({
          conversationId,
          conversationUrl,
          sessionApiKey,
        }),
      );
      const staticUrl = joinWorkspaceUrl(session.baseUrl, path);
      const blob = await fetchWorkspaceFileBlob(staticUrl, path);
      downloadBlob(blob, filename);
    },
    meta: { disableToast: true },
    onError: (error) => {
      const code = classifyWorkspaceFileError(error);
      if (code === "not_found") {
        displayErrorToast(t(I18nKey.FILES$NOT_FOUND_ERROR));
        return;
      }
      if (code === "access_denied") {
        displayErrorToast(t(I18nKey.FILES$ACCESS_DENIED_ERROR));
        return;
      }
      if (code === "binary_unsupported") {
        displayErrorToast(t(I18nKey.FILES$CLOUD_BINARY_DOWNLOAD_UNSUPPORTED));
        return;
      }
      displayErrorToast(t(I18nKey.FILES$DOWNLOAD_ERROR));
    },
  });
}
