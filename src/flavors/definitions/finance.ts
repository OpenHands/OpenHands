import { ChartColumn } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { isSpreadsheetPath } from "#/spreadsheet/spreadsheet-path";
import { MAX_SPREADSHEET_BYTES } from "#/spreadsheet/types";
import type { FlavorDefinition } from "../types";

export const financeFlavor: FlavorDefinition = {
  id: "finance",
  mount: "/finance",
  nameKey: I18nKey.FLAVOR$FINANCE_NAME,
  descriptionKey: I18nKey.FLAVOR$FINANCE_DESCRIPTION,
  icon: ChartColumn,
  conversationFlavor: "finance",
  home: {
    titleKey: I18nKey.FLAVOR$FINANCE_HOME_TITLE,
    subtitleKey: I18nKey.FLAVOR$FINANCE_HOME_SUBTITLE,
    placeholderKey: I18nKey.FLAVOR$FINANCE_HOME_PLACEHOLDER,
    starters: [
      {
        id: "explain",
        titleKey: I18nKey.FLAVOR$FINANCE_STARTER_EXPLAIN_TITLE,
        descriptionKey: I18nKey.FLAVOR$FINANCE_STARTER_EXPLAIN_BODY,
        promptKey: I18nKey.FLAVOR$FINANCE_STARTER_EXPLAIN_PROMPT,
      },
      {
        id: "mistakes",
        titleKey: I18nKey.FLAVOR$FINANCE_STARTER_MISTAKES_TITLE,
        descriptionKey: I18nKey.FLAVOR$FINANCE_STARTER_MISTAKES_BODY,
        promptKey: I18nKey.FLAVOR$FINANCE_STARTER_MISTAKES_PROMPT,
      },
      {
        id: "budget",
        titleKey: I18nKey.FLAVOR$FINANCE_STARTER_BUDGET_TITLE,
        descriptionKey: I18nKey.FLAVOR$FINANCE_STARTER_BUDGET_BODY,
        promptKey: I18nKey.FLAVOR$FINANCE_STARTER_BUDGET_PROMPT,
      },
      {
        id: "compare",
        titleKey: I18nKey.FLAVOR$FINANCE_STARTER_COMPARE_TITLE,
        descriptionKey: I18nKey.FLAVOR$FINANCE_STARTER_COMPARE_BODY,
        promptKey: I18nKey.FLAVOR$FINANCE_STARTER_COMPARE_PROMPT,
      },
    ],
    attachment: {
      labelKey: I18nKey.FLAVOR$FINANCE_ADD_SPREADSHEET,
      hintKey: I18nKey.FLAVOR$FINANCE_ADD_SPREADSHEET_HINT,
      dropTitleKey: I18nKey.FLAVOR$FINANCE_DROP_TITLE,
      rejectedTitleKey: I18nKey.FLAVOR$FINANCE_FILE_REJECTED_TITLE,
      rejectedBodyKey: I18nKey.FLAVOR$FINANCE_FILE_REJECTED_BODY,
      accept: ".xlsx,.csv",
      accepts: (file) =>
        isSpreadsheetPath(file.name) && file.size <= MAX_SPREADSHEET_BYTES,
    },
  },
  conversationPlaceholderKey: I18nKey.FLAVOR$FINANCE_HOME_PLACEHOLDER,
  sidebar: { newConversationKey: I18nKey.FLAVOR$NEW_CHAT },
  recommendedConnectors: [
    {
      id: "quickbooks",
      descriptionKey: I18nKey.FLAVOR$FINANCE_QUICKBOOKS_BODY,
    },
    {
      id: "google-drive",
      descriptionKey: I18nKey.FLAVOR$FINANCE_GOOGLE_DRIVE_BODY,
    },
  ],
  panels: ["spreadsheet"],
  // As large as the spreadsheet panel opens.
  spreadsheetUploadBytes: MAX_SPREADSHEET_BYTES,
};
