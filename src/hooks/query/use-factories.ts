import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import AutomationService from "#/api/automation-service/automation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  FACTORIES_EXPERIMENTAL_FEATURE,
  FACTORY_DASHBOARDS_EXPERIMENTAL_FEATURE,
} from "#/constants/factories";
import { hasAutomationInterface } from "#/manifests/automation-interface";
import type {
  FactoryCardOptions,
  FactoryCardOptionsEntry,
  FactoryCardOptionsList,
  FactoryPage,
  FactoryPagePlacement,
} from "#/types/automation";
import type { CardOptionsChange } from "#/components/features/factories/factory-cards";
import { retryTransientRequest } from "#/utils/transient-error-retry";
import { useCloudLicenseStatus } from "./use-cloud-license-status";
import { useDeploymentSwitch } from "./use-deployment-switch";
import { useDeploymentCapabilities } from "./use-manifest-capabilities";

export const FACTORIES_QUERY_KEY = ["factories"] as const;

/**
 * Whether Factories is on and the active automation service serves factories.
 * Each deployment has one switch: on a cloud backend it is the instance's
 * `enable_factories` flag, and on a local backend it is the agent server's
 * `factories` experimental feature. The other switch is never read.
 * `isLoading` is true until the deployment's capabilities and the switch have
 * answered, and a deployment that does not answer counts as unsupported.
 */
export function useFactoriesSupported() {
  const capabilities = useDeploymentCapabilities({
    enabled: hasAutomationInterface(),
  });
  const { isOn: isTurnedOn, isLoading: isSwitchLoading } = useDeploymentSwitch(
    "isFactoriesEnabled",
    FACTORIES_EXPERIMENTAL_FEATURE,
  );
  return {
    isLoading: capabilities.isLoading || isSwitchLoading,
    isSupported:
      isTurnedOn && AutomationService.supportsFactories(capabilities.data),
  };
}

/**
 * Whether a factory's Overview applies: factories are supported, the
 * deployment's `factory_dashboards` switch is on (the agent server's
 * experimental feature locally, the instance's `enable_factory_dashboards`
 * flag on a cloud backend), and, on a cloud backend, the license grants
 * `factory_dashboards`. A license status that is missing, lacks the key or
 * fails to load counts as not granted. A local backend has no license.
 */
export function useFactoryDashboardsSupported() {
  const { backend } = useActiveBackend();
  const factories = useFactoriesSupported();
  const dashboardsSwitch = useDeploymentSwitch(
    "isFactoryDashboardsEnabled",
    FACTORY_DASHBOARDS_EXPERIMENTAL_FEATURE,
  );
  const license = useCloudLicenseStatus();
  return {
    isLoading:
      factories.isLoading || dashboardsSwitch.isLoading || license.isLoading,
    isSupported:
      factories.isSupported &&
      dashboardsSwitch.isOn &&
      (backend.kind === "local" ||
        license.data?.features?.factory_dashboards === true),
  };
}

export function useFactoryMetricCardReadsSupported() {
  const capabilities = useDeploymentCapabilities({
    enabled: hasAutomationInterface(),
  });
  return {
    isLoading: capabilities.isLoading,
    isSupported: AutomationService.supportsFactoryMetricCardReads(
      capabilities.data,
    ),
  };
}

/** Whether a saved page keeps the card titles and footers chosen on it. */
export function useFactoryPageCardDisplaySupported() {
  const capabilities = useDeploymentCapabilities({
    enabled: hasAutomationInterface(),
  });
  return AutomationService.supportsFactoryPageCardDisplay(capabilities.data);
}

/** Whether each placement's card options are saved apart from the layout. */
export function useFactoryPageCardOptionsSupported() {
  const capabilities = useDeploymentCapabilities({
    enabled: hasAutomationInterface(),
  });
  return {
    isLoading: capabilities.isLoading,
    isSupported: AutomationService.supportsFactoryPageCardOptions(
      capabilities.data,
    ),
  };
}

/** Whether a saved page keeps sample cards. A service without it refuses them. */
export function useFactoryPageSampleCardsSupported() {
  const capabilities = useDeploymentCapabilities({
    enabled: hasAutomationInterface(),
  });
  return AutomationService.supportsFactoryPageSampleCards(capabilities.data);
}

/**
 * The org's factories, newest first. Factory mutations invalidate this query,
 * so a caller that mounts many times can pass a `staleTime` to reuse the list.
 */
export function useFactories({ enabled = true, staleTime = 0 } = {}) {
  const active = useActiveBackend();
  return useQuery({
    queryKey: [...FACTORIES_QUERY_KEY, active.backend.id, active.orgId],
    queryFn: () => AutomationService.listFactories(),
    select: (response) => response.factories,
    staleTime,
    enabled,
  });
}

export function useFactory(id: string, { enabled = true } = {}) {
  const active = useActiveBackend();
  return useQuery({
    queryKey: [...FACTORIES_QUERY_KEY, id, active.backend.id, active.orgId],
    queryFn: () => AutomationService.getFactory(id),
    staleTime: 0,
    enabled: enabled && id !== "",
  });
}

/** Under the factory's own key, so deleting the factory drops its page too. */
const factoryPageQueryKey = (
  id: string,
  active: ReturnType<typeof useActiveBackend>,
) => [
  ...FACTORIES_QUERY_KEY,
  id,
  "pages",
  "default",
  active.backend.id,
  active.orgId,
];

/**
 * A factory's default page: the cards saved for everyone. A service from
 * before factory pages answers 404, which is not tried again.
 */
export function useFactoryPage(id: string, { enabled = true } = {}) {
  const active = useActiveBackend();
  return useQuery({
    queryKey: factoryPageQueryKey(id, active),
    queryFn: () => AutomationService.getFactoryPage(id),
    staleTime: 0,
    enabled: enabled && id !== "",
    retry: retryTransientRequest,
    meta: { disableToast: true },
  });
}

/**
 * The factory comes with each save, not with the hook: an answer can arrive
 * after another factory was opened, and it still belongs to the first one.
 */
export function useSaveFactoryPage() {
  const queryClient = useQueryClient();
  const active = useActiveBackend();
  return useMutation({
    mutationFn: ({
      factoryId,
      ...body
    }: {
      factoryId: string;
      cards: FactoryPagePlacement[] | null;
      version: number;
    }) => AutomationService.saveFactoryPage(factoryId, body),
    meta: { disableToast: true },
    onSuccess: (page, { factoryId }) =>
      queryClient.setQueryData(factoryPageQueryKey(factoryId, active), page),
  });
}

const factoryCardOptionsQueryKey = (
  id: string,
  active: ReturnType<typeof useActiveBackend>,
) => [
  ...FACTORIES_QUERY_KEY,
  id,
  "pages",
  "default",
  "card-options",
  active.backend.id,
  active.orgId,
];

/** The saved options of the placements on a factory's default page. */
export function useFactoryCardOptions(id: string, { enabled = true } = {}) {
  const active = useActiveBackend();
  return useQuery({
    queryKey: factoryCardOptionsQueryKey(id, active),
    queryFn: () => AutomationService.getFactoryCardOptions(id),
    staleTime: 0,
    enabled: enabled && id !== "",
    retry: retryTransientRequest,
    meta: { disableToast: true },
  });
}

/**
 * A placement's `view` with the title and footer a write changed. The cached
 * page can still show an old one, which counts until the placement has its own.
 */
function withWrittenDisplayOptions(
  placement: FactoryPagePlacement,
  options: FactoryCardOptions | null,
): FactoryPagePlacement {
  if (!placement.view) return placement;
  const view = { ...placement.view };
  for (const field of ["title", "footer"] as const) {
    const value = options === null ? null : options[field];
    if (value === undefined) continue;
    if (value === null) delete view[field];
    else Object.assign(view, { [field]: value });
  }
  return { ...placement, view };
}

/** How one placement's options write ended. */
export type CardOptionsResult =
  | { placementId: string; ok: true; entry: FactoryCardOptionsEntry | null }
  | { placementId: string; ok: false; error: unknown };

/**
 * Sends one request per placement, all at once: different placements never
 * conflict. Each one is answered on its own, so one refused card does not
 * stop the others, and every answer updates the saved options.
 */
export function useSaveFactoryCardOptions() {
  const queryClient = useQueryClient();
  const active = useActiveBackend();
  return useMutation({
    mutationFn: async ({
      factoryId,
      changes,
    }: {
      factoryId: string;
      changes: readonly CardOptionsChange[];
    }): Promise<CardOptionsResult[]> => {
      const queryKey = factoryCardOptionsQueryKey(factoryId, active);
      const store = (
        placementId: string,
        entry: FactoryCardOptionsEntry | null,
        written: FactoryCardOptions | null,
      ) => {
        // The refetch after a save takes a while. Until then the cached page
        // would bring a cleared title back, and the next save would write it.
        queryClient.setQueryData<FactoryPage>(
          factoryPageQueryKey(factoryId, active),
          (page) =>
            page?.cards
              ? {
                  ...page,
                  cards: page.cards.map((placement) =>
                    (placement.placement_id ?? placement.card_id) ===
                    placementId
                      ? withWrittenDisplayOptions(placement, written)
                      : placement,
                  ),
                }
              : page,
        );
        queryClient.setQueryData<FactoryCardOptionsList>(queryKey, (list) => {
          const others = (list?.options ?? []).filter(
            (saved) => saved.placement_id !== placementId,
          );
          return {
            options:
              entry && Object.keys(entry.options).length > 0
                ? [...others, entry]
                : others,
          };
        });
      };
      return Promise.all(
        changes.map(async ({ placementId, options }) => {
          try {
            let entry: FactoryCardOptionsEntry | null = null;
            if (options === null) {
              await AutomationService.deleteFactoryCardOptions(
                factoryId,
                placementId,
              );
            } else {
              entry = await AutomationService.patchFactoryCardOptions(
                factoryId,
                placementId,
                options,
              );
            }
            store(placementId, entry, options);
            return { placementId, ok: true as const, entry };
          } catch (error) {
            return { placementId, ok: false as const, error };
          }
        }),
      );
    },
    meta: { disableToast: true },
    // A saved layout can drop placements, and the service drops their options.
    onSettled: (_results, _error, { factoryId }) =>
      queryClient.invalidateQueries({
        queryKey: factoryCardOptionsQueryKey(factoryId, active),
      }),
  });
}

export function useCreateFactory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (name: string) => AutomationService.createFactory(name),
    meta: { disableToast: true },
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: FACTORIES_QUERY_KEY }),
  });
}

export function useRenameFactory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, name }: { id: string; name: string }) =>
      AutomationService.renameFactory(id, name),
    meta: { disableToast: true },
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: FACTORIES_QUERY_KEY }),
  });
}

export function useDeleteFactory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => AutomationService.deleteFactory(id),
    meta: { disableToast: true },
    onSuccess: (_data, id) => {
      // Drop the deleted factory's own query first, so the invalidation below
      // does not refetch it into a 404 while its page is still mounted.
      queryClient.removeQueries({ queryKey: [...FACTORIES_QUERY_KEY, id] });
      void queryClient.invalidateQueries({ queryKey: FACTORIES_QUERY_KEY });
    },
  });
}
