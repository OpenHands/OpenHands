import { useMutation } from "@tanstack/react-query";
import { Sheet } from "lucide-react";
import { useMemo, useState } from "react";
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
import { useWorkspaceFiles } from "#/hooks/query/use-workspace-files";
import { useAutoRefreshFilesOnEdit } from "#/hooks/use-auto-refresh-files-on-edit";
import { useRuntimeIsReady } from "#/hooks/use-runtime-is-ready";
import { useSpreadsheetSelection } from "#/hooks/use-spreadsheet-selection";
import { I18nKey } from "#/i18n/declaration";
import {
  absoluteWorkspacePath,
  SpreadsheetTooLargeError,
} from "#/spreadsheet/load-spreadsheet";
import { sortSpreadsheetPaths } from "#/spreadsheet/pick-spreadsheet";
import { isSpreadsheetPath } from "#/spreadsheet/spreadsheet-path";
import type { ChangedCells } from "#/spreadsheet/types";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { downloadBlob } from "#/utils/utils";

const NO_CHANGES: ChangedCells = {};

interface ShownChanges {
  path: string | null;
  /** The read these were taken from, to notice the next one. */
  from: ChangedCells | null;
  changed: ChangedCells;
}

/**
 * The cells to mark as changed by the agent. A reload that changed nothing
 * keeps the marks of the last one that did, so they stay until the file
 * changes again or another file is opened.
 */
function useShownChanges(
  path: string | null,
  latest: ChangedCells | undefined,
): ChangedCells {
  const [shown, setShown] = useState<ShownChanges>({
    path: null,
    from: null,
    changed: NO_CHANGES,
  });

  if (shown.path !== path) {
    setShown({ path, from: latest ?? null, changed: latest ?? NO_CHANGES });
  } else if (latest && latest !== shown.from) {
    setShown({
      path,
      from: latest,
      changed: Object.keys(latest).length > 0 ? latest : shown.changed,
    });
  }

  return shown.changed;
}

/**
 * The Spreadsheet tab of a conversation's right panel: the newest spreadsheet
 * in the workspace, view only, kept up to date as the agent works on it.
 */
export default function SpreadsheetTab() {
  const { t } = useTranslation("openhands");
  useAutoRefreshFilesOnEdit();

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
  const changed = useShownChanges(path, workbookQuery.data?.changed);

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
      <ConversationTabEmptyState icon={<Sheet />}>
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
        changed={changed}
        onDownload={() => download.mutate(path)}
        isDownloading={download.isPending}
      />
    );
  }

  const tooLarge = workbookQuery.error instanceof SpreadsheetTooLargeError;
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <SpreadsheetHeader
        path={path}
        paths={paths}
        onSelectPath={selectPath}
        changedCount={0}
        onDownload={() => download.mutate(path)}
        isDownloading={download.isPending}
      />
      {workbookQuery.isError ? (
        <ConversationTabEmptyState
          icon={<Sheet />}
          action={
            tooLarge ? undefined : (
              <BrandButton
                type="button"
                variant="secondary"
                testId="spreadsheet-retry"
                onClick={() => workbookQuery.refetch()}
              >
                {t(I18nKey.BUTTON$RETRY)}
              </BrandButton>
            )
          }
        >
          <span role="alert">
            {t(
              tooLarge
                ? I18nKey.SPREADSHEET$TOO_LARGE
                : I18nKey.SPREADSHEET$LOAD_ERROR,
            )}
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
