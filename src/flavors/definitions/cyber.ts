import { Shield } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import type { FlavorDefinition } from "../types";

export const cyberFlavor: FlavorDefinition = {
  id: "cyber",
  mount: "/cyber",
  nameKey: I18nKey.FLAVOR$CYBER_NAME,
  descriptionKey: I18nKey.FLAVOR$CYBER_DESCRIPTION,
  icon: Shield,
  conversationFlavor: "cyber",
  home: {
    titleKey: I18nKey.FLAVOR$CYBER_HOME_TITLE,
    subtitleKey: I18nKey.FLAVOR$CYBER_HOME_SUBTITLE,
    // A security test may only start against a verified domain.
    lockedKey: I18nKey.FLAVOR$CYBER_HOME_LOCKED,
    lockedHintKey: I18nKey.FLAVOR$CYBER_NO_VERIFIED_DOMAIN,
  },
};
