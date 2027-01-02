import { lazy, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { TabWrapper } from "./tab-wrapper";
import { TabContainer } from "./tab-container";
import { TabContentArea } from "./tab-content-area";
import { ConversationTabContentCrossfade } from "./conversation-tab-content-crossfade";
import { useConversationStore } from "#/stores/conversation-store";
import { activeFlavorHasPanel } from "#/flavors/registry";
import { useConversationId } from "#/hooks/use-conversation-id";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";
import { CanvasExtensionConversationPanel } from "#/components/features/canvas-extensions/canvas-extension-conversation-panel";
import {
  CONVERSATION_TAB_LABEL_KEYS,
  isAppConversationTab,
} from "../conversation-tab-ids";

// Lazy load all tab components, including the terminal — xterm + addon-fit +
// xterm.css are large enough that we don't want them in the conversation
// route's eager graph just because the terminal tab might be selected later.
const FilesTab = lazy(() => import("#/routes/files-tab"));
const CommitsTab = lazy(() => import("#/routes/commits-tab"));
const BrowserTab = lazy(() => import("#/routes/browser-tab"));
const PlannerTab = lazy(() => import("#/routes/planner-tab"));
const TaskListTab = lazy(() => import("#/routes/task-list-tab"));
const UsageTab = lazy(() => import("#/routes/usage-tab"));
const ProjectTab = lazy(() => import("#/routes/project-tab"));
const SpreadsheetTab = lazy(() => import("#/routes/spreadsheet-tab"));
const FindingsTab = lazy(() => import("#/routes/findings-tab"));
const Terminal = lazy(() => import("#/components/features/terminal/terminal"));

const TAB_CONFIG = {
  tasklist: { component: TaskListTab },
  files: { component: FilesTab },
  commits: { component: CommitsTab },
  browser: { component: BrowserTab },
  terminal: { component: Terminal },
  planner: { component: PlannerTab },
  usage: { component: UsageTab },
  project: { component: ProjectTab },
  spreadsheet: { component: SpreadsheetTab },
  findings: { component: FindingsTab },
};

export function ConversationTabContent() {
  const { t } = useTranslation("openhands");
  const { selectedTab: storedTab, shouldShownAgentLoading } =
    useConversationStore();
  const { conversationId } = useConversationId();
  const { conversationPanels } = useCanvasExtensionsRuntime();
  // The Project tab exists only while the conversation is in a project.
  const projectId = useConversationProjectId();
  // Likewise a flavor's own tab exists only in the flavor that has it.
  const selectedTab =
    (storedTab === "project" && !projectId) ||
    ((storedTab === "spreadsheet" || storedTab === "findings") &&
      !activeFlavorHasPanel(storedTab))
      ? "files"
      : storedTab;

  const activeTab = useMemo(
    () =>
      TAB_CONFIG[selectedTab as keyof typeof TAB_CONFIG] ?? TAB_CONFIG.files,
    [selectedTab],
  );

  const ActiveComponent = activeTab.component;

  const tabWrapperKey =
    selectedTab === "terminal" || isAppConversationTab(selectedTab)
      ? `${selectedTab}-${conversationId}`
      : (selectedTab ?? "files");

  const label = isAppConversationTab(selectedTab)
    ? (conversationPanels.find((panel) => panel.tab === selectedTab)?.title ??
      selectedTab.split(":")[1])
    : t(CONVERSATION_TAB_LABEL_KEYS[selectedTab ?? "files"]);

  return (
    <TabContainer label={label}>
      <TabContentArea>
        <ConversationTabContentCrossfade
          // Findings are stored on the server: they show while the agent
          // is still starting, and after its sandbox has gone.
          showAgentLoading={
            shouldShownAgentLoading && selectedTab !== "findings"
          }
          tabKey={tabWrapperKey}
        >
          <TabWrapper key={tabWrapperKey}>
            {isAppConversationTab(selectedTab) ? (
              <CanvasExtensionConversationPanel
                tab={selectedTab}
                conversationId={conversationId}
              />
            ) : (
              <ActiveComponent />
            )}
          </TabWrapper>
        </ConversationTabContentCrossfade>
      </TabContentArea>
    </TabContainer>
  );
}
