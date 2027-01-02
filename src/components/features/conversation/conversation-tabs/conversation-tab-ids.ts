import { I18nKey } from "#/i18n/declaration";
import type {
  AppConversationTab,
  BuiltInConversationTab,
  ConversationTab,
} from "#/stores/conversation-store";

/**
 * DOM id of the drawer's tab panel, referenced by every tab's `aria-controls`.
 *
 * The desktop drawer and the mobile `/panel` route each render one tab
 * strip plus one panel, and never both at once, so a constant panel id is
 * unambiguous.
 */
export const CONVERSATION_TAB_PANEL_ID = "conversation-tab-panel";

export function isAppConversationTab(
  tab: ConversationTab | string | null | undefined,
): tab is AppConversationTab {
  return typeof tab === "string" && tab.startsWith("app:");
}

/** Each tab's name: shown in the strip and naming the panel it controls. */
export const CONVERSATION_TAB_LABEL_KEYS: Record<
  BuiltInConversationTab,
  I18nKey
> = {
  files: I18nKey.COMMON$FILES,
  commits: I18nKey.DIFF_VIEWER$COMMITS,
  planner: I18nKey.COMMON$PLANNER,
  tasklist: I18nKey.COMMON$TASK_LIST,
  terminal: I18nKey.COMMON$TERMINAL,
  browser: I18nKey.COMMON$BROWSER,
  usage: I18nKey.COMMON$USAGE,
  project: I18nKey.PROJECTS$PROJECT_TAB,
  spreadsheet: I18nKey.SPREADSHEET$TAB,
  findings: I18nKey.FLAVOR$CYBER_FINDINGS,
};
