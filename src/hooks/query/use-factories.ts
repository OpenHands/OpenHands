import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import AutomationService from "#/api/automation-service/automation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  FACTORIES_EXPERIMENTAL_FEATURE,
  FACTORY_DASHBOARDS_EXPERIMENTAL_FEATURE,
} from "#/constants/factories";
import { hasAutomationInterface } from "#/manifests/automation-interface";
import type { FactoryPagePlacement } from "#/types/automation";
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
