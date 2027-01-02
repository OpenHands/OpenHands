import { Globe, List, Shield } from "lucide-react";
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
    placeholderKey: I18nKey.FLAVOR$CYBER_HOME_PLACEHOLDER,
    starters: [
      {
        id: "full",
        titleKey: I18nKey.FLAVOR$CYBER_STARTER_FULL_TITLE,
        promptKey: I18nKey.FLAVOR$CYBER_STARTER_FULL_PROMPT,
      },
      {
        id: "tls",
        titleKey: I18nKey.FLAVOR$CYBER_STARTER_TLS_TITLE,
        promptKey: I18nKey.FLAVOR$CYBER_STARTER_TLS_PROMPT,
      },
      {
        id: "exposed",
        titleKey: I18nKey.FLAVOR$CYBER_STARTER_EXPOSED_TITLE,
        promptKey: I18nKey.FLAVOR$CYBER_STARTER_EXPOSED_PROMPT,
      },
    ],
  },
  panels: ["findings"],
  serverSetsModel: true,
  conversationPlaceholderKey: I18nKey.FLAVOR$CYBER_CONVERSATION_PLACEHOLDER,
  sidebar: {
    newConversationKey: I18nKey.FLAVOR$CYBER_NEW_TEST,
    conversationsHeadingKey: I18nKey.FLAVOR$CYBER_TESTS_HEADING,
    links: [
      {
        id: "domains",
        to: "/domains",
        labelKey: I18nKey.FLAVOR$CYBER_DOMAINS,
        icon: Globe,
      },
      {
        id: "findings",
        to: "/findings",
        labelKey: I18nKey.FLAVOR$CYBER_FINDINGS,
        icon: List,
      },
    ],
  },
  recommendedConnectors: [
    { id: "datadog", descriptionKey: I18nKey.FLAVOR$CYBER_DATADOG_BODY },
  ],
};
