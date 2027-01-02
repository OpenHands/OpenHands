import { ChartColumn } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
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
};
