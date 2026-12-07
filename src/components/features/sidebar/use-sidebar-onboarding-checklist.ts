import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { useOnboardingCompletion } from "#/components/features/onboarding/use-onboarding-completion";
import { useSuperAdminSetupGuide } from "#/components/features/setup-guide/use-super-admin-setup-guide";
import { useNavigation } from "#/context/navigation-context";
import { useAutomations } from "#/hooks/query/use-automations";
import { useAutomationHealth } from "#/hooks/query/use-automation-health";
import { usePaginatedConversations } from "#/hooks/query/use-paginated-conversations";
import { useSettings } from "#/hooks/query/use-settings";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";
import { useLlmConfigured } from "#/hooks/use-llm-configured";
import { isSubscriptionCredential } from "#/constants/acp-providers";
import { parseMcpConfig } from "#/utils/mcp-config";
import { getLockedCloudHost } from "#/api/agent-server-config";
import { hasAutomationInterface } from "#/manifests/automation-interface";
import {
  isCustomizeChecklistPath,
  SIDEBAR_ONBOARDING_CHECKLIST_ITEM_IDS,
  type SidebarOnboardingChecklistItemId,
} from "./sidebar-onboarding-checklist.constants";
import { isConfigureLlmChecklistItemComplete } from "./sidebar-onboarding-checklist-llm-complete";
import {
  readSidebarOnboardingChecklistCustomizeExplored,
  readSidebarOnboardingChecklistMinimized,
  readSidebarOnboardingChecklistSlackJoined,
  subscribeSidebarOnboardingChecklistDismissed,
  getSidebarOnboardingChecklistDismissedSnapshot,
  writeSidebarOnboardingChecklistCustomizeExplored,
  writeSidebarOnboardingChecklistDismissed,
  writeSidebarOnboardingChecklistMinimized,
  writeSidebarOnboardingChecklistSlackJoined,
} from "./sidebar-onboarding-checklist-storage";

export interface SidebarOnboardingChecklistItemState {
  id: SidebarOnboardingChecklistItemId;
  isComplete: boolean;
}

function hasConfiguredMcpServers(mcpConfig: unknown): boolean {
  return Object.keys(parseMcpConfig(mcpConfig)).length > 0;
}

export function useSidebarOnboardingChecklist() {
  const { isCompleted: onboardingCompleted } = useOnboardingCompletion();
  const setupGuide = useSuperAdminSetupGuide();
  const { currentPath } = useNavigation();
  const isDismissed = useSyncExternalStore(
    subscribeSidebarOnboardingChecklistDismissed,
    getSidebarOnboardingChecklistDismissedSnapshot,
    () => false,
  );
  const [isMinimized, setIsMinimized] = useState(
    readSidebarOnboardingChecklistMinimized,
  );
  const [hasExploredCustomize, setHasExploredCustomize] = useState(
    readSidebarOnboardingChecklistCustomizeExplored,
  );
  const [hasJoinedSlack, setHasJoinedSlack] = useState(
    readSidebarOnboardingChecklistSlackJoined,
  );

  const { data: settings } = useSettings();
  const { isConfigured: isLlmConfigured, isLoading: isLlmConfiguredLoading } =
    useLlmConfigured();
  const { data: profilesData, isLoading: isProfilesLoading } = useLlmProfiles();
  const { data: secrets } = useSearchSecrets();
  const { data: conversationPage } = usePaginatedConversations(1);
  const automationInterfaceAvailable = hasAutomationInterface();
  const { data: healthData } = useAutomationHealth({
    enabled: automationInterfaceAvailable,
  });
  const isAutomationBackendHealthy = healthData?.status === "ok";
  const { data: automationsData } = useAutomations({
    pageSize: 1,
    // @spec AIA-001 — Do not query Automation endpoints that require a missing interface manifest.
    enabled: automationInterfaceAvailable && isAutomationBackendHealthy,
  });

  useEffect(() => {
    if (!isCustomizeChecklistPath(currentPath)) {
      return;
    }

    if (hasExploredCustomize) {
      return;
    }

    writeSidebarOnboardingChecklistCustomizeExplored(true);
    setHasExploredCustomize(true);
  }, [currentPath, hasExploredCustomize]);

  const completionById = useMemo(() => {
    const hasConversation = (conversationPage?.pages[0]?.items.length ?? 0) > 0;
    const hasAutomation = (automationsData?.total ?? 0) > 0;

    return {
      "configure-llm": isConfigureLlmChecklistItemComplete(
        settings,
        isLlmConfigured,
        isLlmConfiguredLoading,
        profilesData,
        isProfilesLoading,
      ),
      "configure-subscription-agent": (secrets ?? []).some((secret) =>
        isSubscriptionCredential(secret.name),
      ),
      "connect-mcp": hasConfiguredMcpServers(
        settings?.agent_settings?.mcp_config,
      ),
      "start-conversation": hasConversation,
      "schedule-task": hasAutomation,
      "customize-agent": hasExploredCustomize,
      "join-slack": hasJoinedSlack,
    } satisfies Record<SidebarOnboardingChecklistItemId, boolean>;
  }, [
    automationsData?.total,
    conversationPage?.pages,
    hasExploredCustomize,
    hasJoinedSlack,
    isLlmConfigured,
    isLlmConfiguredLoading,
    isProfilesLoading,
    profilesData,
    secrets,
    settings,
    settings?.agent_settings?.mcp_config,
  ]);

  const items = useMemo(
    (): SidebarOnboardingChecklistItemState[] =>
      SIDEBAR_ONBOARDING_CHECKLIST_ITEM_IDS.filter(
        (id) =>
          // @spec AIA-001 — Do not link to the 404 Automation route without its interface manifest.
          automationInterfaceAvailable || id !== "schedule-task",
      ).map((id) => ({
        id,
        isComplete: completionById[id],
      })),
    [automationInterfaceAvailable, completionById],
  );

  const completedCount = items.filter((item) => item.isComplete).length;
  const isAllComplete = completedCount === items.length;

  // A canvas locked to a Cloud host (SaaS / self-hosted OHE) never shows the
  // checklist: the main app owns setup there (OHE-3457, OHE-3683).
  const isLockedToCloud = getLockedCloudHost() !== null;

  // The Super Admin setup guide replaces this checklist while it is shown.
  const isVisible =
    !isLockedToCloud &&
    onboardingCompleted &&
    !isDismissed &&
    !isAllComplete &&
    !setupGuide.isLoading &&
    !setupGuide.visible;

  const dismiss = () => {
    writeSidebarOnboardingChecklistDismissed(true);
  };

  const toggleMinimized = () => {
    setIsMinimized((current) => {
      const next = !current;
      writeSidebarOnboardingChecklistMinimized(next);
      return next;
    });
  };

  const markJoinSlackComplete = () => {
    if (hasJoinedSlack) {
      return;
    }
    writeSidebarOnboardingChecklistSlackJoined(true);
    setHasJoinedSlack(true);
  };

  return {
    items,
    completedCount,
    totalCount: items.length,
    isVisible,
    isMinimized,
    dismiss,
    toggleMinimized,
    markJoinSlackComplete,
  };
}
