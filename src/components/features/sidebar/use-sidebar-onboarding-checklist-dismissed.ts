import { useCallback, useEffect, useMemo, useSyncExternalStore } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { getLockedCloudHost } from "#/api/agent-server-config";
import {
  getActiveBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import SettingsService from "#/api/settings-service/settings-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { SETTINGS_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useSettings } from "#/hooks/query/use-settings";
import { Settings } from "#/types/settings";
import {
  clearLegacySidebarOnboardingChecklistDismissed,
  getSidebarOnboardingChecklistDismissedSnapshot,
  readLegacySidebarOnboardingChecklistDismissed,
  subscribeSidebarOnboardingChecklistDismissed,
  writeSidebarOnboardingChecklistDismissed,
} from "./sidebar-onboarding-checklist-storage";

const MUTATION_KEY_PREFIX = "sidebar-onboarding-checklist-dismissed";
const migratingKeys = new Set<string>();

export interface SidebarOnboardingChecklistDismissedState {
  isDismissed: boolean;
  isLoading: boolean;
  setDismissed: (dismissed: boolean) => void;
}

export function useSidebarOnboardingChecklistDismissed(): SidebarOnboardingChecklistDismissedState {
  const active = useActiveBackend();
  const backendId = active.backend.id;
  const { orgId } = active;
  const usesServerSettings =
    active.backend.kind === "local" &&
    !isNoBackend(active.backend) &&
    getLockedCloudHost() === null;

  const localDismissed = useSyncExternalStore(
    subscribeSidebarOnboardingChecklistDismissed,
    getSidebarOnboardingChecklistDismissedSnapshot,
    () => false,
  );

  const queryClient = useQueryClient();
  const settings = useSettings();
  const settingsQueryKey = useMemo(
    () => [...SETTINGS_QUERY_KEYS.byScope("personal"), backendId, orgId],
    [backendId, orgId],
  );
  const migrationKey = `${MUTATION_KEY_PREFIX}:${backendId}:${orgId ?? ""}`;

  const { mutate: saveDismissed, mutateAsync: saveDismissedAsync } =
    useMutation({
      mutationKey: [migrationKey],
      scope: { id: migrationKey },
      mutationFn: async (dismissed: boolean) => {
        const current = getActiveBackend();
        if (current.backend.id !== backendId || current.orgId !== orgId) {
          return false;
        }
        await SettingsService.saveSettings({
          sidebar_onboarding_checklist_dismissed: dismissed,
        });
        return true;
      },
      onMutate: async (dismissed: boolean) => {
        await queryClient.cancelQueries({ queryKey: settingsQueryKey });
        const previousSettings =
          queryClient.getQueryData<Settings>(settingsQueryKey);
        queryClient.setQueryData<Settings>(settingsQueryKey, (cached) =>
          cached
            ? { ...cached, sidebar_onboarding_checklist_dismissed: dismissed }
            : cached,
        );
        return { previousSettings };
      },
      onSuccess: (didSave) => {
        if (didSave) {
          clearLegacySidebarOnboardingChecklistDismissed();
        }
      },
      onError: (_error, _dismissed, context) => {
        if (context?.previousSettings !== undefined) {
          queryClient.setQueryData<Settings>(
            settingsQueryKey,
            context.previousSettings,
          );
        }
      },
      onSettled: async () => {
        if (queryClient.isMutating({ mutationKey: [migrationKey] }) === 1) {
          await queryClient.invalidateQueries({ queryKey: settingsQueryKey });
        }
      },
    });

  const serverDismissed = settings.data?.sidebar_onboarding_checklist_dismissed;
  const legacyDismissed = readLegacySidebarOnboardingChecklistDismissed();

  useEffect(() => {
    if (
      !usesServerSettings ||
      !settings.isSuccess ||
      serverDismissed !== undefined ||
      legacyDismissed === null
    ) {
      return;
    }
    if (migratingKeys.has(migrationKey)) {
      return;
    }
    migratingKeys.add(migrationKey);
    saveDismissedAsync(legacyDismissed)
      .then((didSave) => {
        if (didSave) {
          clearLegacySidebarOnboardingChecklistDismissed();
        }
      })
      .catch(() => undefined)
      .finally(() => {
        migratingKeys.delete(migrationKey);
      });
  }, [
    usesServerSettings,
    settings.isSuccess,
    serverDismissed,
    legacyDismissed,
    migrationKey,
    saveDismissedAsync,
  ]);

  const setDismissed = useCallback(
    (dismissed: boolean) => {
      if (!usesServerSettings) {
        writeSidebarOnboardingChecklistDismissed(dismissed);
        return;
      }
      saveDismissed(dismissed);
    },
    [usesServerSettings, saveDismissed],
  );

  const isLoading = usesServerSettings && Boolean(settings.isLoading);
  const isDismissed = usesServerSettings
    ? (serverDismissed ?? legacyDismissed ?? false)
    : localDismissed;

  return {
    isDismissed,
    isLoading,
    setDismissed,
  };
}
