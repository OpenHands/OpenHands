import { useMutation } from "@tanstack/react-query";
import { Download, RefreshCw, Sheet, Upload } from "lucide-react";
import { useMemo, useRef } from "react";
import { useTranslation } from "react-i18next";
import { downloadWorkspaceFile } from "#/api/workspace-file-download.api";
import { ConversationTabEmptyState } from "#/components/features/conversation/conversation-tab-empty-state";
import { RuntimeWaitingState } from "#/components/features/conversation-panel/runtime-waiting-state";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SpreadsheetHeader } from "#/components/features/spreadsheet/spreadsheet-header";
import { SpreadsheetView } from "#/components/features/spreadsheet/spreadsheet-view";
import {
  useSpreadsheetWorkbook,
  useSpreadsheetWorkspace,
} from "#/hooks/query/use-spreadsheet-workbook";
import { useChatAttachmentUpload } from "#/hooks/chat/use-chat-attachment-upload";
import { useWorkspaceFiles } from "#/hooks/query/use-workspace-files";
import { useAutoRefreshFilesOnEdit } from "#/hooks/use-auto-refresh-files-on-edit";
import { useRefreshFilesOnUserMessage } from "#/hooks/use-refresh-files-on-user-message";
import { useRuntimeIsReady } from "#/hooks/use-runtime-is-ready";
import { useSpreadsheetSelection } from "#/hooks/use-spreadsheet-selection";
import { I18nKey } from "#/i18n/declaration";
import {
  absoluteWorkspacePath,
  SpreadsheetTooLargeError,
} from "#/spreadsheet/load-spreadsheet";
import { sortSpreadsheetPaths } from "#/spreadsheet/pick-spreadsheet";
import { isSpreadsheetPath } from "#/spreadsheet/spreadsheet-path";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { downloadBlob } from "#/utils/utils";

/**
 * The Spreadsheet tab of a conversation's right panel: the newest spreadsheet
 * in the workspace, view only, kept up to date as the agent works on it.
 */
export default function SpreadsheetTab() {
  const { t } = useTranslation("openhands");
  useAutoRefreshFilesOnEdit();
  useRefreshFilesOnUserMessage();
  const { handleUpload } = useChatAttachmentUpload();
  const addInputRef = useRef<HTMLInputElement>(null);

  const runtimeIsReady = useRuntimeIsReady();
  const workspace = useSpreadsheetWorkspace();
  const filesQuery = useWorkspaceFiles();
  const paths = useMemo(
    () =>
      filesQuery.data
        ? sortSpreadsheetPaths(filesQuery.data.filter(isSpreadsheetPath))
        : null,
    [filesQuery.data],
  );
  const [path, selectPath] = useSpreadsheetSelection(
    workspace?.conversationId ?? null,
    paths,
  );
  const workbookQuery = useSpreadsheetWorkbook(path);

  const download = useMutation({
    mutationFn: async (file: string) => {
      if (!workspace) throw new Error("No conversation");
      const bytes = await downloadWorkspaceFile({
        conversationId: workspace.conversationId,
        conversationUrl: workspace.conversationUrl,
        sessionApiKey: workspace.sessionApiKey,
        path: absoluteWorkspacePath(workspace.root, file),
      });
      downloadBlob(bytes, file.split("/").pop() || file);
    },
    // The toast below is the only one for a failed download.
    meta: { disableToast: true },
    onError: () => displayErrorToast(t(I18nKey.FILES$DOWNLOAD_ERROR)),
  });

  // Nothing can be listed or read until the conversation's sandbox is up.
  if (!runtimeIsReady) {
    return <RuntimeWaitingState testId="spreadsheet-runtime-waiting" />;
  }

  if (!paths) {
    return (
      <div
        className="skeleton-stagger flex h-full flex-col gap-2 p-3"
        data-testid="spreadsheet-loading"
        aria-busy="true"
      >
        <div className="skeleton h-7 w-1/3" />
        <div className="skeleton min-h-0 flex-1" />
      </div>
    );
  }

  if (!path) {
    return (
      <ConversationTabEmptyState
        icon={<Sheet />}
        action={
          <>
            <input
              ref={addInputRef}
              type="file"
              multiple
              accept=".xlsx,.csv"
              className="hidden"
              data-testid="spreadsheet-add-input"
              onChange={(event) => {
                // Added to the message box; it reaches the workspace with the
                // next message.
                handleUpload(Array.from(event.target.files ?? []));
                if (addInputRef.current) addInputRef.current.value = "";
              }}
            />
            <BrandButton
              type="button"
              variant="primary"
              testId="spreadsheet-add"
              startContent={<Upload className="size-3.5" aria-hidden />}
              onClick={() => addInputRef.current?.click()}
            >
              {t(I18nKey.FLAVOR$FINANCE_ADD_SPREADSHEET)}
            </BrandButton>
          </>
        }
      >
        <span className="block font-semibold text-contrast">
          {t(I18nKey.SPREADSHEET$EMPTY_TITLE)}
        </span>
        {t(I18nKey.SPREADSHEET$EMPTY_BODY)}
      </ConversationTabEmptyState>
    );
  }

  if (workbookQuery.data) {
    return (
      <SpreadsheetView
        key={path}
        path={path}
        paths={paths}
        onSelectPath={selectPath}
        workbook={workbookQuery.data.workbook}
        changed={workbookQuery.data.changed}
        onDownload={() => download.mutate(path)}
        isDownloading={download.isPending}
      />
    );
  }

  const tooLarge =
    workbookQuery.error instanceof SpreadsheetTooLargeError
      ? workbookQuery.error
      : null;
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <SpreadsheetHeader
        path={path}
        paths={paths}
        onSelectPath={selectPath}
        changedCount={0}
        // A file too large to show offers its download in the panel itself.
        onDownload={tooLarge ? undefined : () => download.mutate(path)}
        isDownloading={download.isPending}
        isOpening={!workbookQuery.isError}
      />
      {workbookQuery.isError ? (
        <ConversationTabEmptyState
          icon={<Sheet />}
          action={
            tooLarge ? (
              <BrandButton
                type="button"
                variant="secondary"
                testId="spreadsheet-too-large-download"
                isDisabled={download.isPending}
                startContent={<Download className="size-3.5" aria-hidden />}
                onClick={() => download.mutate(path)}
              >
                {t(I18nKey.FILES$DOWNLOAD)}
              </BrandButton>
            ) : (
              <BrandButton
                type="button"
                variant="secondary"
                testId="spreadsheet-retry"
                startContent={<RefreshCw className="size-3.5" aria-hidden />}
                onClick={() => workbookQuery.refetch()}
              >
                {t(I18nKey.SPREADSHEET$TRY_AGAIN)}
              </BrandButton>
            )
          }
        >
          <span role="alert">
            <span className="block font-semibold text-contrast">
              {t(
                tooLarge
                  ? I18nKey.SPREADSHEET$TOO_LARGE_TITLE
                  : I18nKey.SPREADSHEET$LOAD_ERROR_TITLE,
              )}
            </span>
            {tooLarge
              ? t(I18nKey.SPREADSHEET$TOO_LARGE_BODY, {
                  name: path.split("/").pop(),
                  size: Math.round(tooLarge.bytes / (1024 * 1024)),
                })
              : t(I18nKey.SPREADSHEET$LOAD_ERROR_BODY)}
          </span>
        </ConversationTabEmptyState>
      ) : (
        <div
          className="min-h-0 flex-1 p-3"
          data-testid="spreadsheet-loading"
          aria-busy="true"
        >
          <div className="skeleton h-full w-full" />
        </div>
      )}
    </div>
  );
}
