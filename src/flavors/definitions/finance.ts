import { ChartColumn } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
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
  },
  panels: ["spreadsheet"],
  // As large as the spreadsheet panel opens.
  spreadsheetUploadBytes: MAX_SPREADSHEET_BYTES,
};
