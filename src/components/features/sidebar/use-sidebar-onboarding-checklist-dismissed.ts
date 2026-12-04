import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useState } from "react";
import SettingsService from "#/api/settings-service/settings-service.api";
import { useSettings } from "#/hooks/query/use-settings";
import { SETTINGS_QUERY_KEYS } from "#/hooks/query/query-keys";
import {
  SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
} from "./sidebar-onboarding-checklist.constants";
import {
  readSidebarOnboardingChecklistDismissed,
  writeSidebarOnboardingChecklistDismissed,
} from "./sidebar-onboarding-checklist-storage";

/**
 * Result of {@link useSidebarOnboardingChecklistDismissed}.
 */
export interface SidebarOnboardingChecklistDismissedResult {
  /** True when the user has dismissed the checklist. */
  isDismissed: boolean;
  /** True while the initial settings load is in flight. */
  isLoading: boolean;
  /** Persistently dismiss the checklist (server + localStorage fallback). */
  dismiss: () => void;
  /** Restore the checklist (remove the dismissed flag). */
  restore: () => void;
}

/**
 * Tracks whether the sidebar "Getting Started" checklist has been dismissed.
 *
 * Persisted on the agent-server via `misc_settings.app_preferences` so the
 * preference follows the user across browser sessions. On first load, any
 * browser-local legacy value is hydrated up to the server (once), matching
 * the migration pattern used by `home_pinned_automations`.
 *
 * Cross-tab sync still works: writes also touch localStorage, which dispatches
 * the `storage` event so other tabs invalidate their settings query and refetch.
 */
export function useSidebarOnboardingChecklistDismissed(): SidebarOnboardingChecklistDismissedResult {
  const queryClient = useQueryClient();
  const { data: settings, isLoading } = useSettings();

  const settingsQueryKey = useMemo(
    () => SETTINGS_QUERY_KEYS.byScope("personal"),
    [],
  );

  // Keep a local optimistic copy so we can roll back on save failure.
  const [localDismissed, setLocalDismissed] = useState<boolean | null>(null);

  const { mutate: saveDismissed } = useMutation({
    mutationFn: async (dismissed: boolean) => {
      await SettingsService.saveSettings({
        sidebar_onboarding_checklist_dismissed: dismissed,
      });
      return dismissed;
    },
    onMutate: async (dismissed) => {
      await queryClient.cancelQueries({ queryKey: settingsQueryKey });
      const previous = queryClient.getQueryData(settingsQueryKey);
      queryClient.setQueryData(settingsQueryKey, (cached: any) =>
        cached
          ? {
              ...cached,
              sidebar_onboarding_checklist_dismissed: dismissed,
            }
          : cached,
      );
      // Update localStorage for same-tab event dispatch + cross-tab sync.
      writeSidebarOnboardingChecklistDismissed(dismissed);
      setLocalDismissed(dismissed);
      return { previous };
    },
    onError: (_err, _dismissed, context) => {
      if (context?.previous !== undefined) {
        queryClient.setQueryData(settingsQueryKey, context.previous);
      }
      setLocalDismissed(null);
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: settingsQueryKey });
    },
  });

  const serverDismissed =
    settings?.sidebar_onboarding_checklist_dismissed === true;
  // The server value is authoritative once settings have loaded. Before that,
  // fall back to the optimistic local copy (if any) or false so the checklist
  // does not flash into view while settings load.
  const isDismissed = isLoading
    ? (localDismissed ?? false)
    : (settings?.sidebar_onboarding_checklist_dismissed ?? localDismissed ?? false);

  // --- Legacy hydration: copy browser-local value up to the server once ------
  useEffect(() => {
    if (isLoading) return;
    if (settings?.sidebar_onboarding_checklist_dismissed !== undefined) {
      // Server already has a value — nothing to migrate.
      return;
    }
    const legacyValue = readSidebarOnboardingChecklistDismissed();
    if (!legacyValue) {
      // No legacy value either — default stays "not dismissed".
      return;
    }
    saveDismissed(legacyValue, {
      onSuccess: () => {
        // After a successful migration the server is authoritative.
        if (typeof window !== "undefined") {
          window.localStorage.removeItem(
            SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
          );
        }
      },
      onError: () => undefined, // Keep legacy value for older backends that can't handle it.
    });
  }, [isLoading, settings?.sidebar_onboarding_checklist_dismissed, saveDismissed]);

  // --- Cross-tab sync -------------------------------------------------------
  // When another tab writes to localStorage, invalidate our settings query
  // so we pick up the fresh server value on the next fetch.
  useEffect(() => {
    const handleStorage = (e: StorageEvent) => {
      if (
        e.key !== SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY
      ) {
        return;
      }
      void queryClient.invalidateQueries({ queryKey: settingsQueryKey });
    };
    window.addEventListener("storage", handleStorage);
    return () => window.removeEventListener("storage", handleStorage);
  }, [queryClient, settingsQueryKey]);

  const dismiss = useCallback(() => saveDismissed(true), [saveDismissed]);
  const restore = useCallback(() => saveDismissed(false), [saveDismissed]);

  return { isDismissed, isLoading, dismiss, restore };
}
