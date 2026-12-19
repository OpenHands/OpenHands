import React, {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  useSyncExternalStore,
} from "react";
import type { ExtraProps } from "react-markdown";
import { useTranslation } from "react-i18next";
import {
  getSnapshot,
  subscribeActiveBackend,
} from "#/api/backend-registry/active-store";
import ConversationService from "#/api/conversation-service/conversation-service.api";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useUserConversation } from "#/hooks/query/use-user-conversation";
import { useWorkspaceFiles } from "#/hooks/query/use-workspace-files";
import { useDownloadConversationWorkspaceFile } from "#/hooks/use-download-workspace-file";
import { I18nKey } from "#/i18n/declaration";
import DownloadIcon from "#/icons/u-download.svg?react";
import { openWorkspaceFile } from "#/services/canvas-ui";
import {
  getPathBasename,
  looksLikeWorkspaceFilePath,
  toFilesTabPath,
} from "#/utils/path-utils";
import { cn } from "#/utils/utils";
import { isKnownBinaryWorkspaceFile } from "#/utils/workspace-file-utils";
import { code as defaultCode } from "../markdown/code";
import { anchor as defaultAnchor } from "../markdown/anchor";

/** True while rendering Markdown descendants of an existing `<a>`. */
const InMarkdownLinkContext = createContext(false);

/**
 * Workspace paths available for chat Markdown linking. Absent outside
 * ChatInterface (e.g. unit tests) so ChatCode never requires QueryClient.
 */
export const WorkspaceFilesForChatContext = createContext<string[] | undefined>(
  undefined,
);

interface WorkspaceFileActionsContextValue {
  conversationId: string | null;
  workingDir?: string | null;
  isCloud: boolean;
  downloadFile: (path: string) => Promise<void>;
}

const WorkspaceFileActionsContext =
  createContext<WorkspaceFileActionsContextValue | null>(null);

/** Fetches workspace files once for the chat tree and exposes them to path links. */
export function WorkspaceFilesForChatProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const { conversationId } = useOptionalConversationId();
  const { data } = useWorkspaceFiles();
  // Read the conversation's own query rather than the shared singleton so
  // reply downloads stay pinned to the conversation that rendered the reply.
  const { data: conversation } = useUserConversation(conversationId ?? null);
  const snapshot = useSyncExternalStore(
    subscribeActiveBackend,
    getSnapshot,
    getSnapshot,
  );
  const isCloud = snapshot.active.backend.kind === "cloud";
  const { mutateAsync: downloadWorkspaceFile } =
    useDownloadConversationWorkspaceFile();

  const scopedConversation =
    conversation?.id === conversationId ? conversation : null;
  const conversationUrl = scopedConversation?.conversation_url;
  const sessionApiKey = scopedConversation?.session_api_key;
  const selectedRepository = scopedConversation?.selected_repository;
  const workingDir = scopedConversation?.workspace?.working_dir;

  const downloadFile = useCallback(
    async (path: string) => {
      if (!conversationId) return;
      await downloadWorkspaceFile({
        path,
        conversationId,
        conversationUrl,
        sessionApiKey,
        selectedRepository,
        workingDir,
        isCloud,
      });
    },
    [
      conversationId,
      conversationUrl,
      downloadWorkspaceFile,
      isCloud,
      selectedRepository,
      sessionApiKey,
      workingDir,
    ],
  );

  const actionsValue = useMemo<WorkspaceFileActionsContextValue>(
    () => ({
      conversationId: conversationId ?? null,
      workingDir,
      isCloud,
      downloadFile,
    }),
    [conversationId, downloadFile, isCloud, workingDir],
  );

  return (
    <WorkspaceFilesForChatContext.Provider value={data}>
      <WorkspaceFileActionsContext.Provider value={actionsValue}>
        {children}
      </WorkspaceFileActionsContext.Provider>
    </WorkspaceFilesForChatContext.Provider>
  );
}

type CodeProps = React.ClassAttributes<HTMLElement> &
  React.HTMLAttributes<HTMLElement> &
  ExtraProps;

type AnchorProps = React.ClassAttributes<HTMLAnchorElement> &
  React.AnchorHTMLAttributes<HTMLAnchorElement> &
  ExtraProps;

type StrongProps = React.ClassAttributes<HTMLElement> &
  React.HTMLAttributes<HTMLElement> &
  ExtraProps;

/** Flatten React children to plain text, or null if mixed nodes. */
function getPlainText(children: React.ReactNode): string | null {
  if (children == null || typeof children === "boolean") return "";
  if (typeof children === "string" || typeof children === "number") {
    return String(children);
  }
  if (Array.isArray(children)) {
    const parts = children.map(getPlainText);
    if (parts.some((part) => part === null)) return null;
    return parts.join("");
  }
  return null;
}

/**
 * Only link paths that currently exist in the conversation workspace.
 * workingDir comes from the conversation's own query (with a matching-id
 * ConversationService fallback for standalone tests).
 */
function useExistingWorkspacePath(candidate: string): string | null {
  const files = useContext(WorkspaceFilesForChatContext);
  const actionsContext = useContext(WorkspaceFileActionsContext);
  const { conversationId } = useOptionalConversationId();
  if (!files?.length || !looksLikeWorkspaceFilePath(candidate)) return null;

  const currentConversation = ConversationService.getCurrentConversation();
  const effectiveConversationId =
    actionsContext?.conversationId ?? conversationId ?? null;
  const fallbackWorkingDir =
    !effectiveConversationId ||
    currentConversation?.id === effectiveConversationId
      ? currentConversation?.workspace?.working_dir
      : undefined;
  const workingDir = actionsContext?.workingDir ?? fallbackWorkingDir;
  const normalized = toFilesTabPath(candidate, workingDir);
  if (!normalized) return null;
  return files.includes(normalized) ? normalized : null;
}

function ChatMarkdownPathLink({
  path,
  className,
  children,
}: {
  path: string;
  className?: string;
  children: React.ReactNode;
}) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const actionsContext = useContext(WorkspaceFileActionsContext);
  const [isDownloading, setIsDownloading] = useState(false);

  const effectiveConversationId =
    actionsContext?.conversationId ?? conversationId;
  const filename = getPathBasename(path) || path;
  const canDownload =
    Boolean(actionsContext && effectiveConversationId) &&
    (!actionsContext?.isCloud || !isKnownBinaryWorkspaceFile(path));

  const handleDownload = async () => {
    if (!actionsContext || isDownloading) return;
    setIsDownloading(true);
    try {
      await actionsContext.downloadFile(path);
    } catch {
      // Error toast is already displayed by useDownloadConversationWorkspaceFile.
    } finally {
      setIsDownloading(false);
    }
  };

  if (!canDownload) {
    return (
      <button
        type="button"
        data-testid="markdown-file-path-link"
        aria-label={t(I18nKey.FILES$OPEN_FILE, { file: filename })}
        title={path}
        className={cn(
          className,
          "cursor-pointer rounded border border-surface-raised bg-surface-raised px-code-inline-x py-code-inline-y font-mono text-foreground hover:underline",
        )}
        onClick={(event) => {
          event.stopPropagation();
          openWorkspaceFile(path, effectiveConversationId);
        }}
      >
        {children}
      </button>
    );
  }

  return (
    <span
      data-testid="markdown-file-path-chip"
      className="inline-flex items-center align-baseline rounded border border-surface-raised bg-surface-raised font-mono text-foreground"
    >
      <button
        type="button"
        data-testid="markdown-file-path-link"
        aria-label={t(I18nKey.FILES$OPEN_FILE, { file: filename })}
        title={path}
        className={cn(
          className,
          "cursor-pointer px-code-inline-x py-code-inline-y text-foreground hover:underline",
        )}
        onClick={(event) => {
          event.stopPropagation();
          openWorkspaceFile(path, effectiveConversationId);
        }}
      >
        {children}
      </button>
      <button
        type="button"
        data-testid="markdown-file-path-download"
        disabled={isDownloading}
        aria-label={t(I18nKey.FILES$DOWNLOAD_FILE, { file: filename })}
        title={t(I18nKey.FILES$DOWNLOAD)}
        className="inline-flex cursor-pointer items-center justify-center border-l border-border-subtle px-1 py-code-inline-y text-muted hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50"
        onClick={(event) => {
          event.stopPropagation();
          void handleDownload();
        }}
      >
        <DownloadIcon width={12} height={12} aria-hidden />
      </button>
    </span>
  );
}

/**
 * Chat-only inline code: existing workspace paths become Files-drawer buttons.
 * Nested under an existing Markdown link → stay plain `<code>`.
 */
export function ChatCode(props: CodeProps) {
  const { children, className } = props;
  const inLink = useContext(InMarkdownLinkContext);
  const match = /language-(\w+)/.exec(className || "");
  const codeString = String(children).replace(/\n$/, "");
  const isMultiline = String(children).includes("\n");
  const existingPath = useExistingWorkspacePath(
    !match && !isMultiline && !inLink ? codeString : "",
  );

  if (existingPath) {
    return (
      <ChatMarkdownPathLink path={existingPath} className={className}>
        {children}
      </ChatMarkdownPathLink>
    );
  }

  return defaultCode(props);
}

/**
 * Agents often emphasize paths with `**file.md**` instead of backticks.
 * Link those only when the whole strong span is an existing workspace file.
 */
export function ChatStrong(props: StrongProps) {
  const { children } = props;
  const inLink = useContext(InMarkdownLinkContext);
  const text = getPlainText(children)?.trim() ?? "";
  const existingPath = useExistingWorkspacePath(!inLink ? text : "");

  if (existingPath) {
    return (
      <ChatMarkdownPathLink path={existingPath}>
        {children}
      </ChatMarkdownPathLink>
    );
  }

  return <strong>{children}</strong>;
}

/** Marks descendants so nested path tokens are not turned into a button. */
export function ChatAnchor(props: AnchorProps) {
  return (
    <InMarkdownLinkContext.Provider value>
      {defaultAnchor(props)}
    </InMarkdownLinkContext.Provider>
  );
}
