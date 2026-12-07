import {
  useIsMutating,
  useMutation,
  useQueryClient,
} from "@tanstack/react-query";
import { useCallback, useMemo, useSyncExternalStore } from "react";
import { useTranslation } from "react-i18next";
import SettingsService from "#/api/settings-service/settings-service.api";
import {
  getActiveBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { SETTINGS_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useSettings } from "#/hooks/query/use-settings";
import { I18nKey } from "#/i18n/declaration";
import type { Settings } from "#/types/settings";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { retrieveAxiosErrorMessage } from "#/utils/retrieve-axios-error-message";
import {
  getSidebarOnboardingChecklistDismissedSnapshot,
  subscribeSidebarOnboardingChecklistDismissed,
  writeSidebarOnboardingChecklistDismissed,
} from "./sidebar-onboarding-checklist-storage";

const CHECKLIST_DISMISSED_MUTATION_KEY =
  "sidebar-onboarding-checklist-dismissed";

interface SidebarOnboardingChecklistDismissedState {
  isDismissed: boolean;
  isLoading: boolean;
  isPending: boolean;
  setDismissed: (dismissed: boolean) => void;
}

export function useSidebarOnboardingChecklistDismissed(): SidebarOnboardingChecklistDismissedState {
  const { t } = useTranslation("openhands");
  const active = useActiveBackend();
  const usesAgentServer =
    active.backend.kind === "local" && !isNoBackend(active.backend);
  const settings = useSettings();
  const queryClient = useQueryClient();
  const browserDismissed = useSyncExternalStore(
    subscribeSidebarOnboardingChecklistDismissed,
    getSidebarOnboardingChecklistDismissedSnapshot,
    () => false,
  );

  const settingsQueryKey = useMemo(
    () => [
      ...SETTINGS_QUERY_KEYS.byScope("personal"),
      active.backend.id,
      active.orgId,
    ],
    [active.backend.id, active.orgId],
  );
  const mutationKey = useMemo(
    () => [CHECKLIST_DISMISSED_MUTATION_KEY, active.backend.id, active.orgId],
    [active.backend.id, active.orgId],
  );

  const { mutate } = useMutation({
    mutationKey,
    scope: { id: mutationKey.join(":") },
    mutationFn: async (dismissed: boolean) => {
      const current = getActiveBackend();
      if (
        current.backend.id !== active.backend.id ||
        current.orgId !== active.orgId ||
        current.backend.kind !== "local" ||
        isNoBackend(current.backend)
      ) {
        return false;
      }
      await SettingsService.saveSettings({
        getting_started_checklist_dismissed: dismissed,
      });
      return true;
    },
    onSuccess: async (didSave, dismissed) => {
      if (!didSave) return;
      queryClient.setQueryData<Settings>(settingsQueryKey, (current) =>
        current
          ? { ...current, getting_started_checklist_dismissed: dismissed }
          : current,
      );
      await queryClient.invalidateQueries({ queryKey: settingsQueryKey });
    },
    onError: (error) => {
      displayErrorToast(
        retrieveAxiosErrorMessage(error) || t(I18nKey.ERROR$GENERIC),
      );
    },
  });
  const isPending = useIsMutating({ mutationKey, exact: true }) > 0;

  const setDismissed = useCallback(
    (dismissed: boolean) => {
      if (!usesAgentServer) {
        writeSidebarOnboardingChecklistDismissed(dismissed);
        return;
      }
      if (!settings.data || isPending) return;
      mutate(dismissed);
    },
    [isPending, mutate, settings.data, usesAgentServer],
  );

  return {
    // Never seed a local Agent Server from the legacy browser value. Settings
    // PATCH has no compare-and-set, so migration could race and overwrite a
    // preference written by another session. An existing server value wins;
    // an absent value uses the visible-by-default fallback.
    isDismissed: usesAgentServer
      ? (settings.data?.getting_started_checklist_dismissed ?? false)
      : browserDismissed,
    isLoading: usesAgentServer && !settings.data,
    isPending: usesAgentServer && isPending,
    setDismissed,
  };
}
