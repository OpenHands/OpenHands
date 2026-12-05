import { DiffEditor, Editor, Monaco } from "@monaco-editor/react";
import React from "react";
import { editor as editor_t } from "monaco-editor";
import { useTranslation } from "react-i18next";
import {
  LuFileDiff,
  LuFileMinus,
  LuFilePlus,
  LuHistory,
  LuGitCompareArrows,
  LuFileCheck,
} from "react-icons/lu";
import { IconType } from "react-icons/lib";
import { GitChangeStatus } from "#/api/open-hands.types";
import { I18nKey } from "#/i18n/declaration";
import { getLanguageFromPath } from "#/utils/get-language-from-path";
import { cn } from "#/utils/utils";
import { ChevronDown, ChevronRight } from "lucide-react";
import { useUnifiedGitDiff } from "#/hooks/query/use-unified-git-diff";
import { useColorTheme } from "#/hooks/use-color-theme";
import { MarkdownRenderer } from "#/components/features/markdown/markdown-renderer";
import { COLOR_THEMES, type ColorThemeKey } from "#/themes/color-themes";
import { Typography } from "#/ui/typography";
import { LoadingSpinner } from "./loading-spinner";
import { EditorContainer } from "./editor-container";
import { AccordionPanel } from "./accordion-panel";

type ViewMode = "diff" | "old" | "new";

const VIEW_MODES: { mode: ViewMode; icon: IconType; labelKey: I18nKey }[] = [
  { mode: "old", icon: LuHistory, labelKey: I18nKey.DIFF_VIEWER$VIEW_MODE_OLD },
  { mode: "diff", icon: LuGitCompareArrows, labelKey: I18nKey.FILES$DIFF_VIEW },
  {
    mode: "new",
    icon: LuFileCheck,
    labelKey: I18nKey.DIFF_VIEWER$VIEW_MODE_NEW,
  },
];

const SHARED_EDITOR_OPTIONS: editor_t.IEditorOptions = {
  renderValidationDecorations: "off",
  readOnly: true,
  scrollBeyondLastLine: false,
  minimap: { enabled: false },
  automaticLayout: true,
  scrollbar: { alwaysConsumeMouseWheel: false },
};

/** Cap opened diff/editor panes so a large file doesn't dominate the drawer. */
export const MAX_DIFF_EDITOR_HEIGHT_PX = 600;

function clampDiffEditorHeight(height: number): number {
  return Math.min(height, MAX_DIFF_EDITOR_HEIGHT_PX);
}

const STATUS_MAP: Record<GitChangeStatus, string | IconType> = {
  A: LuFilePlus,
  D: LuFileMinus,
  M: LuFileDiff,
  R: "Renamed",
  U: "Untracked",
};

const MONACO_THEME_NAMES: Record<ColorThemeKey, string> = {
  "openhands-deepsea": "openhands-diff-dark",
  "openhands-neutral": "openhands-diff-dark",
  "openhands-neo": "openhands-diff-dark",
  "light-plus": "openhands-diff-light-plus",
  "solarized-light": "openhands-diff-solarized-light",
  paper: "openhands-diff-paper",
};

const beforeMount = (monaco: Monaco) => {
  monaco.editor.defineTheme("openhands-diff-dark", {
    base: "vs-dark",
    inherit: true,
    rules: [
      { token: "comment", foreground: "6a9955" },
      { token: "keyword", foreground: "569cd6" },
      { token: "string", foreground: "ce9178" },
      { token: "number", foreground: "b5cea8" },
    ],
    colors: {
      "diffEditor.insertedTextBackground": "#014b01AA",
      "diffEditor.removedTextBackground": "#750000AA",
      "diffEditor.insertedLineBackground": "#003f00AA",
      "diffEditor.removedLineBackground": "#5a0000AA",
      "diffEditor.border": "var(--oh-border-subtle)",
      "editorUnnecessaryCode.border": "#00000000",
      "editorUnnecessaryCode.opacity": "rgba(0, 0, 0, 0.467)",
    },
  });

  monaco.editor.defineTheme("openhands-diff-light-plus", {
    base: "vs",
    inherit: true,
    rules: [
      { token: "comment", foreground: "008000" },
      { token: "keyword", foreground: "0000FF" },
      { token: "string", foreground: "A31515" },
      { token: "number", foreground: "098658" },
    ],
    colors: {
      "editor.background": "#FFFFFF",
      "editor.foreground": "#1F1F1F",
      "diffEditor.insertedTextBackground": "#9BB95566",
      "diffEditor.removedTextBackground": "#FF818266",
      "diffEditor.insertedLineBackground": "#E9F5DD",
      "diffEditor.removedLineBackground": "#FFEBE9",
      "diffEditor.border": "#D4D4D4",
      "editorUnnecessaryCode.border": "#00000000",
      "editorUnnecessaryCode.opacity": "rgba(31, 31, 31, 0.45)",
    },
  });

  monaco.editor.defineTheme("openhands-diff-solarized-light", {
    base: "vs",
    inherit: true,
    rules: [
      { token: "comment", foreground: "93A1A1" },
      { token: "keyword", foreground: "859900" },
      { token: "string", foreground: "2AA198" },
      { token: "number", foreground: "D33682" },
    ],
    colors: {
      "editor.background": "#FDF6E3",
      "editor.foreground": "#657B83",
      "diffEditor.insertedTextBackground": "#85990044",
      "diffEditor.removedTextBackground": "#DC322F3D",
      "diffEditor.insertedLineBackground": "#E7E8C9",
      "diffEditor.removedLineBackground": "#F5D5C8",
      "diffEditor.border": "#D7D0BC",
      "editorUnnecessaryCode.border": "#00000000",
      "editorUnnecessaryCode.opacity": "rgba(88, 110, 117, 0.5)",
    },
  });

  monaco.editor.defineTheme("openhands-diff-paper", {
    base: "vs",
    inherit: true,
    rules: [
      { token: "", foreground: "241C17" },
      { token: "comment", foreground: "615448", fontStyle: "italic" },
      { token: "keyword", foreground: "241C17", fontStyle: "bold" },
      { token: "string", foreground: "45572F" },
      { token: "number", foreground: "9A2616" },
      { token: "type", foreground: "6A3B56" },
      { token: "delimiter", foreground: "453B33" },
    ],
    colors: {
      "editor.background": "#F8F0E1",
      "editor.foreground": "#241C17",
      "editorLineNumber.foreground": "#615448",
      "editorLineNumber.activeForeground": "#241C17",
      "editor.selectionBackground": "#9A26162E",
      "editor.inactiveSelectionBackground": "#9A26161A",
      "editor.lineHighlightBackground": "#F3E7D3",
      "editorGutter.background": "#F8F0E1",
      // Brackets stay in ink rather than Monaco's rainbow pair colours.
      "editorBracketHighlight.foreground1": "#453B33",
      "editorBracketHighlight.foreground2": "#453B33",
      "editorBracketHighlight.foreground3": "#453B33",
      "diffEditor.insertedTextBackground": "#45572F1F",
      "diffEditor.removedTextBackground": "#9A26161F",
      "diffEditor.insertedLineBackground": "#E6E1CF",
      "diffEditor.removedLineBackground": "#F1E0D1",
      "diffEditor.border": "#CABCA6",
      "editorUnnecessaryCode.border": "#00000000",
      "editorUnnecessaryCode.opacity": "rgba(36, 28, 23, 0.45)",
    },
  });
};

// Own the models for exactly the editor's lifetime, including accordion exits.
function FileDiffEditor(props: React.ComponentProps<typeof DiffEditor>) {
  const monacoRef = React.useRef<Monaco>(null);
  const modelId = encodeURIComponent(React.useId());
  const originalModelPath = `inmemory://file-diff/${modelId}/original`;
  const modifiedModelPath = `inmemory://file-diff/${modelId}/modified`;

  React.useEffect(
    () => () => {
      const monaco = monacoRef.current;
      if (!monaco) return;

      // Models exist before onMount runs. Capture this instance's models now,
      // then release them after the child wrapper has disposed its editor.
      const original = monaco.editor.getModel(
        monaco.Uri.parse(originalModelPath),
      );
      const modified = monaco.editor.getModel(
        monaco.Uri.parse(modifiedModelPath),
      );
      queueMicrotask(() => {
        original?.dispose();
        modified?.dispose();
      });
    },
    [originalModelPath, modifiedModelPath],
  );

  return (
    <DiffEditor
      {...props}
      originalModelPath={originalModelPath}
      modifiedModelPath={modifiedModelPath}
      keepCurrentOriginalModel
      keepCurrentModifiedModel
      beforeMount={(monaco) => {
        monacoRef.current = monaco;
        props.beforeMount?.(monaco);
      }}
    />
  );
}

export interface FileDiffViewerProps {
  path: string;
  type: GitChangeStatus;
  /**
   * When set, show the file's diff as changed by this commit instead of
   * the working-tree-vs-base diff. Deleted files render their content in
   * commit mode (both sides come from git objects).
   */
  commit?: string;
  /**
   * Controlled accordion open state. When omitted, the row manages its own
   * expand/collapse (used by unit tests and standalone embeds).
   */
  isExpanded?: boolean;
  /** Required with `isExpanded` for controlled accordion lists. */
  onToggle?: () => void;
}

export function FileDiffViewer({
  path,
  type,
  commit,
  isExpanded: controlledExpanded,
  onToggle,
}: FileDiffViewerProps) {
  const { t } = useTranslation("openhands");
  const colorTheme = useColorTheme();
  const monacoTheme = MONACO_THEME_NAMES[colorTheme];
  const isLightTheme = COLOR_THEMES[colorTheme].appearance === "light";
  const [uncontrolledExpanded, setUncontrolledExpanded] = React.useState(false);
  const isControlled = controlledExpanded !== undefined;
  const isExpanded = isControlled ? controlledExpanded : uncontrolledExpanded;
  const isCollapsed = !isExpanded;
  const handleToggle = () => {
    if (isControlled) {
      onToggle?.();
      return;
    }
    setUncontrolledExpanded((prev) => !prev);
  };
  const [editorHeight, setEditorHeight] = React.useState(0);
  const [hasMeasuredEditorHeight, setHasMeasuredEditorHeight] =
    React.useState(false);
  const [viewMode, setViewMode] = React.useState<ViewMode>("diff");
  const diffEditorRef = React.useRef<editor_t.IStandaloneDiffEditor>(null);
  const singleEditorRef = React.useRef<editor_t.IStandaloneCodeEditor>(null);

  const isAdded = type === "A" || type === "U";
  const isDeleted = type === "D";

  const filePath = React.useMemo(() => {
    if (type === "R") {
      const parts = path.split(/\s+/).slice(1);
      return parts[parts.length - 1];
    }
    return path;
  }, [path, type]);

  const {
    data: diff,
    isLoading,
    isError,
    isRefetching,
    refetch,
  } = useUnifiedGitDiff({
    filePath,
    type,
    enabled: !isCollapsed,
    commit,
  });

  const updateEditorHeight = React.useCallback(() => {
    if (!diffEditorRef.current) return;
    const originalEditor = diffEditorRef.current.getOriginalEditor();
    const modifiedEditor = diffEditorRef.current.getModifiedEditor();
    if (originalEditor && modifiedEditor) {
      setEditorHeight(
        clampDiffEditorHeight(
          Math.max(
            originalEditor.getContentHeight(),
            modifiedEditor.getContentHeight(),
          ) + 20,
        ),
      );
      setHasMeasuredEditorHeight(true);
    }
  }, []);

  const updateSingleEditorHeight = React.useCallback(() => {
    if (singleEditorRef.current) {
      setEditorHeight(
        clampDiffEditorHeight(singleEditorRef.current.getContentHeight() + 20),
      );
      setHasMeasuredEditorHeight(true);
    }
  }, []);

  // Reset measured height when collapsing or switching view modes so the
  // next paint doesn't flash a stale editor size before Monaco remeasures.
  React.useEffect(() => {
    setHasMeasuredEditorHeight(false);
    setEditorHeight(0);
  }, [isCollapsed, viewMode]);

  const handleDiffEditorMount = (editor: editor_t.IStandaloneDiffEditor) => {
    diffEditorRef.current = editor;
    updateEditorHeight();
    editor.getOriginalEditor().onDidContentSizeChange(updateEditorHeight);
    editor.getModifiedEditor().onDidContentSizeChange(updateEditorHeight);
  };

  const handleSingleEditorMount = (editor: editor_t.IStandaloneCodeEditor) => {
    singleEditorRef.current = editor;
    updateSingleEditorHeight();
    editor.onDidContentSizeChange(updateSingleEditorHeight);
  };

  const status = (type === "U" ? STATUS_MAP.A : STATUS_MAP[type]) || "?";
  const statusIcon =
    typeof status === "string" ? (
      <Typography.Text>{status}</Typography.Text>
    ) : (
      React.createElement(status, { className: "w-4 h-4 shrink-0" })
    );

  const isFetchingData = isLoading || isRefetching;
  const language = getLanguageFromPath(filePath);
  const isMarkdownFile = language === "markdown";
  const singleViewContent =
    viewMode === "old" ? (diff?.original ?? "") : (diff?.modified ?? "");

  const showViewModeToggle = !isDeleted;
  const viewModeControlsVisible = !isCollapsed && showViewModeToggle;

  const renderEditorShell = (editor: React.ReactNode) => (
    <div
      className={cn(
        "relative w-full",
        // Collapse layout space until Monaco reports a real content height so
        // expand doesn't flash a placeholder editor size.
        !hasMeasuredEditorHeight && "h-0 overflow-hidden",
      )}
    >
      <EditorContainer
        height={
          hasMeasuredEditorHeight ? editorHeight : clampDiffEditorHeight(400)
        }
        className={cn(
          !hasMeasuredEditorHeight && "absolute inset-x-0 top-0 invisible",
        )}
      >
        {editor}
      </EditorContainer>
    </div>
  );

  const renderContent = () => {
    if (viewMode === "diff") {
      return renderEditorShell(
        <FileDiffEditor
          data-testid="file-diff-viewer"
          className="w-full h-full"
          language={language}
          original={isAdded ? "" : (diff?.original ?? "")}
          modified={isDeleted ? "" : (diff?.modified ?? "")}
          theme={monacoTheme}
          onMount={handleDiffEditorMount}
          beforeMount={beforeMount}
          options={{
            ...SHARED_EDITOR_OPTIONS,
            renderSideBySide: !isAdded && !isDeleted,
            hideUnchangedRegions: { enabled: true },
            // The gutter only offers "Revert Block", which needs a writable
            // modified side, so it is always empty here. Monaco 0.55 also
            // leaks it on dispose: its menu outlives the editor's context-key
            // service and throws if a context change is still debounced.
            renderGutterMenu: false,
          }}
        />,
      );
    }

    if (isMarkdownFile) {
      return (
        <div
          className={cn(
            "w-full border-b border-border overflow-auto p-4 bg-canvas-base prose max-w-none max-h-(--markdown-preview-max-height)",
            !isLightTheme && "prose-invert",
          )}
          data-testid="markdown-preview"
          style={
            {
              "--markdown-preview-max-height": `${MAX_DIFF_EDITOR_HEIGHT_PX}px`,
            } as React.CSSProperties
          }
        >
          <MarkdownRenderer
            content={singleViewContent}
            includeStandard
            includeHeadings
          />
        </div>
      );
    }

    return renderEditorShell(
      <Editor
        data-testid="file-single-viewer"
        className="w-full h-full"
        language={language}
        value={singleViewContent}
        theme={monacoTheme}
        beforeMount={beforeMount}
        onMount={handleSingleEditorMount}
        options={SHARED_EDITOR_OPTIONS}
      />,
    );
  };

  return (
    <div data-testid="file-diff-viewer-outer" className="w-full flex flex-col">
      <div
        className="flex h-10 items-center px-3 border-b border-border hover:cursor-pointer"
        onClick={handleToggle}
      >
        <span className="text-sm w-full text-content flex items-center gap-2 min-w-0">
          <span className="inline-flex w-4 h-4 shrink-0 items-center justify-center">
            {isFetchingData ? (
              <LoadingSpinner className="w-4 h-4" />
            ) : (
              statusIcon
            )}
          </span>
          <strong className="min-w-0 flex-1 truncate font-medium">
            {filePath}
          </strong>
          {showViewModeToggle && (
            <span
              className={cn(
                "flex items-center gap-0.5 shrink-0",
                !viewModeControlsVisible && "invisible pointer-events-none",
              )}
              onClick={(e) => e.stopPropagation()}
              aria-hidden={!viewModeControlsVisible}
            >
              {VIEW_MODES.map(({ mode, icon: Icon, labelKey }) => (
                <button
                  key={mode}
                  data-testid={`view-mode-${mode}`}
                  type="button"
                  tabIndex={viewModeControlsVisible ? 0 : -1}
                  aria-pressed={viewMode === mode}
                  aria-label={t(labelKey)}
                  onClick={() => setViewMode(mode)}
                  className={cn(
                    "p-1 rounded transition-colors cursor-pointer",
                    viewMode === mode
                      ? "bg-interactive-hover text-contrast"
                      : "text-muted hover:bg-interactive-hover hover:text-contrast",
                  )}
                >
                  <Icon className="w-4 h-4" />
                </button>
              ))}
            </span>
          )}
          <button
            data-testid="collapse"
            type="button"
            aria-label={t(
              isCollapsed ? I18nKey.BUTTON$EXPAND : I18nKey.BUTTON$COLLAPSE,
            )}
            className="shrink-0 text-muted"
          >
            {isCollapsed ? (
              <ChevronRight className="w-4 h-4" aria-hidden />
            ) : (
              <ChevronDown className="w-4 h-4" aria-hidden />
            )}
          </button>
        </span>
      </div>

      <AccordionPanel open={isExpanded}>
        {isDeleted && !commit ? (
          <div
            data-testid="file-deleted-message"
            className="w-full border-b border-border p-4 bg-canvas-base text-text-dim text-sm"
          >
            {t(I18nKey.DIFF_VIEWER$FILE_DELETED)}
          </div>
        ) : diff !== undefined ? (
          // Keep the last good diff visible when a background refresh fails.
          renderContent()
        ) : (
          isError && (
            <div
              role="alert"
              data-testid="file-diff-load-error"
              className="w-full flex items-center gap-3 border-b border-border p-4 bg-canvas-base text-sm"
            >
              <span className="flex-1 text-text-dim">
                {t(I18nKey.DIFF_VIEWER$LOAD_FAILED)}
              </span>
              <button
                type="button"
                disabled={isRefetching}
                onClick={() => refetch()}
                className="shrink-0 rounded-md border border-border px-3 py-1 text-contrast hover:bg-interactive-hover disabled:opacity-50 cursor-pointer disabled:cursor-default"
              >
                {t(I18nKey.DIFF_VIEWER$RETRY)}
              </button>
            </div>
          )
        )}
      </AccordionPanel>
    </div>
  );
}
