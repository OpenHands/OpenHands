import { I18nKey } from "#/i18n/declaration";
import type { ConversationTab } from "#/stores/conversation-store";

/**
 * DOM id of the drawer's tab panel, referenced by every tab's `aria-controls`.
 *
 * The desktop drawer and the mobile `/panel` route each render one tab
 * strip plus one panel, and never both at once, so a constant panel id is
 * unambiguous.
 */
export const CONVERSATION_TAB_PANEL_ID = "conversation-tab-panel";

/** Each tab's name: shown in the strip and naming the panel it controls. */
export const CONVERSATION_TAB_LABEL_KEYS: Record<ConversationTab, I18nKey> = {
  files: I18nKey.COMMON$FILES,
  commits: I18nKey.DIFF_VIEWER$COMMITS,
  planner: I18nKey.COMMON$PLANNER,
  tasklist: I18nKey.COMMON$TASK_LIST,
  terminal: I18nKey.COMMON$TERMINAL,
  browser: I18nKey.COMMON$BROWSER,
  usage: I18nKey.COMMON$USAGE,
  project: I18nKey.PROJECTS$PROJECT_TAB,
};

/**
 * Tabs a project conversation leaves out of its strip and its tabs menu: the
 * user follows the project, not each conversation's workspace. A link in the
 * chat can still open one (a file, a diff, the plan); it then shows while
 * open, like an unpinned tab.
 */
export const PROJECT_HIDDEN_TABS: ReadonlySet<ConversationTab> = new Set([
  "files",
  "commits",
  "planner",
  "terminal",
]);

export function isTabHiddenInProject(
  tab: string | null,
  projectId: string | undefined,
): boolean {
  return Boolean(projectId) && PROJECT_HIDDEN_TABS.has(tab as ConversationTab);
}

/** The tab the drawer opens on when none is chosen. */
export function defaultConversationTab(
  projectId: string | undefined,
): ConversationTab {
  return projectId ? "project" : "files";
}
