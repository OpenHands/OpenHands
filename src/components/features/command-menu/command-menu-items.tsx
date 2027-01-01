import React from "react";
import {
  Bot,
  Brain,
  Container,
  Gauge,
  FolderKanban,
  Home,
  Keyboard,
  KeyRound,
  ListTodo,
  FlaskConical,
  PanelsTopLeft,
  Route,
  Settings,
  ShieldCheck,
  Sparkles,
  Users,
  Zap,
} from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import {
  automationListPath,
  getInterfaceCopy,
  hasAutomationInterface,
} from "#/manifests/automation-interface";
import { getLockedCloudHost } from "#/api/agent-server-config";
import type { BackendKind } from "#/api/backend-registry/types";
import {
  LOCKED_CLOUD_SETTINGS_NAV_PATH,
  MEMBERS_SETTINGS_PATH,
} from "#/constants/settings-nav";
import { isApplePlatform } from "#/utils/utils";
import {
  turnIntoProjectLabel,
  type TurnIntoProjectCommand,
} from "#/hooks/mutation/use-turn-into-project";

const ICON_SIZE = 18;

export const COMMAND_MENU_ROUTE = {
  conversations: "/conversations",
  customize: "/customize",
  automations: automationListPath(),
  settings: "/settings",
  agentSettings: "/agents",
  metaLlmSettings: "/settings/meta-llm",
  condenserSettings: "/settings/condenser",
  agentContextSettings: "/settings/agent-context",
  verificationSettings: "/settings/verification",
  conversationLimitsSettings: "/settings/conversation-limits",
  runtimeSettings: "/settings/runtime",
  appSettings: "/settings/app",
  experimentalSettings: "/settings/experimental",
  membersSettings: MEMBERS_SETTINGS_PATH,
} as const;

export type CommandMenuGroupId = "navigation" | "settings" | "actions";
export type CommandMenuItemId =
  | "new-chat"
  | "customize"
  | "automations"
  | "settings"
  | "agent-settings"
  | "provider-connections-settings"
  | "meta-llm-settings"
  | "condenser-settings"
  | "agent-context-settings"
  | "verification-settings"
  | "conversation-limits-settings"
  | "runtime-settings"
  | "app-settings"
  | "experimental-settings"
  | "members-settings"
  | "toggle-sidebar"
  | "turn-into-project";

export interface CommandMenuItemDefinition {
  id: CommandMenuItemId;
  group: CommandMenuGroupId;
  /** Absent on an item whose copy a manifest owns, which sets the literal. */
  titleKey?: I18nKey;
  descriptionKey?: I18nKey;
  keywordsKey?: I18nKey;
  /** Literal copy, for an item a manifest owns. */
  title?: string;
  description?: string;
  keywords?: string;
  icon: React.ReactElement;
  to?: string;
  perform?: () => void;
}

/**
 * An item's copy: its literal when a manifest owns the item, its translation
 * otherwise.
 */
export function commandMenuItemCopy(
  literal: string | undefined,
  key: I18nKey | undefined,
  translate: (key: I18nKey) => string,
): string {
  if (literal !== undefined) return literal;
  return key === undefined ? "" : translate(key);
}

/**
 * The open-menu shortcut as the platform spells it: ⌘K on Apple platforms,
 * Ctrl+K elsewhere. The key handler accepts either modifier everywhere.
 */
export function getCommandMenuShortcutKey(): I18nKey {
  return isApplePlatform()
    ? I18nKey.COMMAND_MENU$SHORTCUT
    : I18nKey.COMMAND_MENU$SHORTCUT_CTRL;
}

export const COMMAND_MENU_GROUP_LABELS: Record<CommandMenuGroupId, I18nKey> = {
  navigation: I18nKey.COMMAND_MENU$GROUP_NAVIGATION,
  settings: I18nKey.COMMAND_MENU$GROUP_SETTINGS,
  actions: I18nKey.COMMAND_MENU$GROUP_ACTIONS,
};

export const COMMAND_MENU_GROUP_ORDER: CommandMenuGroupId[] = [
  "navigation",
  "settings",
  "actions",
];

export const createCommandMenuItems = ({
  toggleSidebar,
  backendKind,
  includeDesktopSidebarToggle,
  turnIntoProject,
  agentProfilesAvailable,
  hasMemberSignIn = false,
  providerConnectionsAvailable = true,
}: {
  toggleSidebar: () => void;
  backendKind: BackendKind;
  includeDesktopSidebarToggle: boolean;
  agentProfilesAvailable: boolean;
  /** Someone is signed in as a member of this Canvas host (Members page). */
  hasMemberSignIn?: boolean;
  providerConnectionsAvailable?: boolean;
  /** The open conversation's Turn into project command, while Projects is on. */
  turnIntoProject?: TurnIntoProjectCommand;
}): CommandMenuItemDefinition[] => {
  const desktopSidebarToggleItem: CommandMenuItemDefinition = {
    id: "toggle-sidebar",
    group: "actions",
    titleKey: I18nKey.COMMAND_MENU$TOGGLE_SIDEBAR_TITLE,
    descriptionKey: I18nKey.COMMAND_MENU$TOGGLE_SIDEBAR_DESCRIPTION,
    keywordsKey: I18nKey.COMMAND_MENU$TOGGLE_SIDEBAR_KEYWORDS,
    icon: <Keyboard size={ICON_SIZE} />,
    perform: toggleSidebar,
  };

  const items: CommandMenuItemDefinition[] = [
    {
      id: "new-chat",
      group: "navigation",
      titleKey: I18nKey.COMMAND_MENU$NEW_CHAT_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$NEW_CHAT_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$NEW_CHAT_KEYWORDS,
      icon: <Home size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.conversations,
    },
    {
      id: "customize",
      group: "navigation",
      titleKey: I18nKey.COMMAND_MENU$CUSTOMIZE_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$CUSTOMIZE_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$CUSTOMIZE_KEYWORDS,
      icon: <Sparkles size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.customize,
    },
    // The automation interface owns this entry's copy, so an absent manifest
    // leaves the command menu without it rather than with host copy.
    ...(hasAutomationInterface()
      ? [
          {
            id: "automations" as const,
            group: "navigation" as const,
            title: getInterfaceCopy().commandMenuTitle,
            description: getInterfaceCopy().commandMenuDescription,
            keywords: getInterfaceCopy().commandMenuKeywords,
            icon: <Zap size={ICON_SIZE} />,
            to: COMMAND_MENU_ROUTE.automations,
          },
        ]
      : []),
    {
      id: "settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$SETTINGS_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$SETTINGS_KEYWORDS,
      icon: <Settings size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.settings,
    },
    {
      id: "agent-settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$AGENT_SETTINGS_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$AGENT_SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$AGENT_SETTINGS_KEYWORDS,
      icon: <Bot size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.agentSettings,
    },
    // Provider connections are listed and edited on the Agent page, below
    // the agent profile list, so this entry lands where they are managed.
    {
      id: "provider-connections-settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$PROVIDER_CONNECTIONS_SETTINGS_TITLE,
      descriptionKey:
        I18nKey.COMMAND_MENU$PROVIDER_CONNECTIONS_SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$PROVIDER_CONNECTIONS_SETTINGS_KEYWORDS,
      icon: <KeyRound size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.agentSettings,
    },
    {
      id: "meta-llm-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_META_LLM,
      descriptionKey: I18nKey.SETTINGS$PAGE_META_LLM_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$META_LLM_SETTINGS_KEYWORDS,
      icon: <Route size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.metaLlmSettings,
    },
    {
      id: "condenser-settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$CONDENSER_SETTINGS_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$CONDENSER_SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$CONDENSER_SETTINGS_KEYWORDS,
      icon: <ListTodo size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.condenserSettings,
    },
    {
      id: "agent-context-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_AGENT_CONTEXT,
      descriptionKey: I18nKey.SETTINGS$PAGE_AGENT_CONTEXT_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$AGENT_CONTEXT_SETTINGS_KEYWORDS,
      icon: <Brain size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.agentContextSettings,
    },
    {
      id: "verification-settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$VERIFICATION_SETTINGS_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$VERIFICATION_SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$VERIFICATION_SETTINGS_KEYWORDS,
      icon: <ShieldCheck size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.verificationSettings,
    },
    {
      id: "conversation-limits-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_CONVERSATION_LIMITS,
      descriptionKey: I18nKey.SETTINGS$PAGE_CONVERSATION_LIMITS_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$CONVERSATION_LIMITS_SETTINGS_KEYWORDS,
      icon: <Gauge size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.conversationLimitsSettings,
    },
    {
      id: "runtime-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_RUNTIME,
      descriptionKey: I18nKey.SETTINGS$PAGE_RUNTIME_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$RUNTIME_SETTINGS_KEYWORDS,
      icon: <Container size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.runtimeSettings,
    },
    {
      id: "app-settings",
      group: "settings",
      titleKey: I18nKey.COMMAND_MENU$APP_SETTINGS_TITLE,
      descriptionKey: I18nKey.COMMAND_MENU$APP_SETTINGS_DESCRIPTION,
      keywordsKey: I18nKey.COMMAND_MENU$APP_SETTINGS_KEYWORDS,
      icon: <PanelsTopLeft size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.appSettings,
    },
    {
      id: "experimental-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_EXPERIMENTAL,
      descriptionKey: I18nKey.SETTINGS$PAGE_EXPERIMENTAL_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$EXPERIMENTAL_SETTINGS_KEYWORDS,
      icon: <FlaskConical size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.experimentalSettings,
    },
    {
      id: "members-settings",
      group: "settings",
      titleKey: I18nKey.SETTINGS$NAV_MEMBERS,
      descriptionKey: I18nKey.SETTINGS$PAGE_MEMBERS_SUBLINE,
      keywordsKey: I18nKey.COMMAND_MENU$MEMBERS_SETTINGS_KEYWORDS,
      icon: <Users size={ICON_SIZE} />,
      to: COMMAND_MENU_ROUTE.membersSettings,
    },
    ...(includeDesktopSidebarToggle ? [desktopSidebarToggleItem] : []),
    ...(turnIntoProject
      ? [
          {
            id: "turn-into-project",
            group: "actions",
            titleKey: turnIntoProjectLabel(turnIntoProject.action),
            descriptionKey:
              turnIntoProject.action === "open"
                ? I18nKey.COMMAND_MENU$OPEN_ITS_PROJECT_DESCRIPTION
                : I18nKey.COMMAND_MENU$TURN_INTO_PROJECT_DESCRIPTION,
            keywordsKey: I18nKey.COMMAND_MENU$TURN_INTO_PROJECT_KEYWORDS,
            icon: <FolderKanban size={ICON_SIZE} />,
            perform: turnIntoProject.run,
          } satisfies CommandMenuItemDefinition,
        ]
      : []),
  ];

  // Locked-to-Cloud (SaaS / self-hosted OHE) lists only the Application page;
  // the OHE settings shell owns the rest (OHE-3168).
  const isLockedToCloud = getLockedCloudHost() !== null;
  // Locally each agent profile has its own condenser.
  const isCloud = backendKind === "cloud";

  return items.filter(
    (item) =>
      (isCloud ||
        (item.to !== COMMAND_MENU_ROUTE.condenserSettings &&
          item.to !== COMMAND_MENU_ROUTE.metaLlmSettings)) &&
      (agentProfilesAvailable ||
        item.to !== COMMAND_MENU_ROUTE.agentSettings) &&
      (providerConnectionsAvailable ||
        item.id !== "provider-connections-settings") &&
      // Experimental features live on a local agent server.
      (!isCloud || item.to !== COMMAND_MENU_ROUTE.experimentalSettings) &&
      (hasMemberSignIn || item.to !== COMMAND_MENU_ROUTE.membersSettings) &&
      (!isLockedToCloud ||
        item.group !== "settings" ||
        item.to === COMMAND_MENU_ROUTE.settings ||
        item.to === LOCKED_CLOUD_SETTINGS_NAV_PATH),
  );
};
