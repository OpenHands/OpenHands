import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useSyncExternalStore } from "react";
import {
  getActiveBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import SettingsService from "#/api/settings-service/settings-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { SETTINGS_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useSettings } from "#/hooks/query/use-settings";
import type { Settings } from "#/types/settings";
import {
  getStoredSidebarOnboardingChecklistDismissed,
  subscribeSidebarOnboardingChecklistDismissed,
  writeSidebarOnboardingChecklistDismissed,
} from "./sidebar-onboarding-checklist-storage";

const MUTATION_KEY = "getting-started-checklist-dismissed";

/**
 * Backends whose browser-stored value is being copied to the server. Several
 * components mount this hook at once; this keeps them from starting duplicate
 * copies.
 */
const hydratingBackends = new Set<string>();

/**
 * Whether the user hid the sidebar Getting Started checklist. The settings
 * switch, the checklist's dismiss button and the onboarding skip checkbox all
 * read and write through this hook.
 *
 * Local backends persist the preference in `misc_settings.app_preferences` on
 * the agent-server, so it follows the user across browsers. Cloud backends,
 * and Canvas with no backend, keep it in localStorage.
 */
export function useSidebarOnboardingChecklistDismissed() {
  const active = useActiveBackend();
  const backendId = active.backend.id;
  const { orgId } = active;
  const usesServerSettings =
    active.backend.kind === "local" && !isNoBackend(active.backend);

  const storedDismissed = useSyncExternalStore(
    subscribeSidebarOnboardingChecklistDismissed,
    getStoredSidebarOnboardingChecklistDismissed,
    () => null,
  );

  const queryClient = useQueryClient();
  const settings = useSettings();
  const settingsQueryKey = useMemo(
    () => [...SETTINGS_QUERY_KEYS.byScope("personal"), backendId, orgId],
    [backendId, orgId],
  );
  const mutationKey = useMemo(
    () => [MUTATION_KEY, backendId, orgId],
    [backendId, orgId],
  );

  const { mutate: saveDismissed, mutateAsync: saveDismissedAsync } =
    useMutation({
      mutationKey,
      // Run saves one at a time so an older value never lands after a newer one.
      scope: { id: mutationKey.join(":") },
      mutationFn: async (dismissed: boolean) => {
        // A save queued on one backend must never write into another.
        const current = getActiveBackend();
        if (current.backend.id !== backendId || current.orgId !== orgId) {
          return false;
        }
        await SettingsService.saveSettings({
          getting_started_checklist_dismissed: dismissed,
        });
        return true;
      },
      onSuccess: async (didSave, dismissed) => {
        if (!didSave) return;
        if (queryClient.getQueryData<Settings>(settingsQueryKey)) {
          queryClient.setQueryData<Settings>(settingsQueryKey, (cached) =>
            cached
              ? { ...cached, getting_started_checklist_dismissed: dismissed }
              : cached,
          );
          return;
        }
        // Settings were still loading; that response may predate this save.
        await queryClient.invalidateQueries({ queryKey: settingsQueryKey });
      },
    });

  // A save in flight is shown right away on every surface. When it fails it
  // leaves this list, and the surfaces fall back to the persisted value.
  const pendingSaves = useMutationState({
    filters: { mutationKey, status: "pending" },
    select: (mutation) => mutation.state.variables as boolean,
  });
  const pendingDismissed = pendingSaves.at(-1);

  const serverDismissed = settings.data?.getting_started_checklist_dismissed;
  const hasServerValue = typeof serverDismissed === "boolean";

  // Copy a value an older Canvas stored in this browser, once, when the
  // server has none. A server value always wins over the browser's.
  useEffect(() => {
    if (
      !usesServerSettings ||
      !settings.isSuccess ||
      hasServerValue ||
      storedDismissed === null
    ) {
      return;
    }
    const hydrationKey = mutationKey.join(":");
    if (hydratingBackends.has(hydrationKey)) return;
    hydratingBackends.add(hydrationKey);
    saveDismissedAsync(storedDismissed)
      // Leave the server without a value on failure; the next mount retries.
      .catch(() => undefined)
      .finally(() => hydratingBackends.delete(hydrationKey));
  }, [
    usesServerSettings,
    settings.isSuccess,
    hasServerValue,
    storedDismissed,
    mutationKey,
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

  if (!usesServerSettings) {
    return {
      isDismissed: storedDismissed ?? false,
      isLoading: false,
      setDismissed,
    };
  }

  return {
    isDismissed:
      pendingDismissed ?? serverDismissed ?? storedDismissed ?? false,
    // Until settings load, the saved value is unknown.
    isLoading: settings.isLoading === true,
    setDismissed,
  };
}
