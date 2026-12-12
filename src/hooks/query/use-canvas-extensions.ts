import { useQuery } from "@tanstack/react-query";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import { isNoBackend } from "#/api/backend-registry/active-store";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { CANVAS_EXTENSIONS_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";

/** How often an open tab re-reads the organization's approved Apps. */
const CLOUD_REFETCH_INTERVAL_MS = 60_000;

function useInstalledCanvasExtensionsQuery(enabled: boolean) {
  const active = useActiveBackend();
  const connectionRevision = active.backend.connectionRevision ?? 0;

  return useQuery({
    queryKey: CANVAS_EXTENSIONS_QUERY_KEYS.installed(
      active.backend.id,
      active.orgId,
      connectionRevision,
    ),
    // A refusal is null data, not an error, so a refetch doesn't reset to loading.
    queryFn: () => CanvasExtensionsService.listInstalled(),
    enabled,
    retry: false,
    staleTime: 0,
    refetchOnWindowFocus: true,
    // An App removed for the organization has to leave a tab that stays open,
    // and Apps turned on for it appear without a reload.
    refetchInterval:
      active.backend.kind === "cloud" ? CLOUD_REFETCH_INTERVAL_MS : false,
    meta: {
      backendId: active.backend.id,
      // An old backend returning 404 is an expected capability result. The
      // management page renders it and the global runtime stays quiet.
      disableToast: true,
    },
  });
}

/** Whether the active backend may be asked for its Apps. */
function useCanvasAppsSwitch() {
  const { backend, orgId } = useActiveBackend();
  const cloudConfig = useCloudIntegrationsConfig();

  if (isNoBackend(backend) || backend.kind !== "cloud") {
    return {
      isCloud: false,
      isOn: !isNoBackend(backend),
      isLoading: false,
    };
  }
  return {
    isCloud: true,
    isOn: !!orgId && cloudConfig.data?.isCanvasAppsEnabled === true,
    isLoading: cloudConfig.isLoading,
  };
}

/**
 * Cloud instances can turn Apps on per organization and refuse the list for
 * the rest, so cloud support waits for the list (`isLoading` until it answers).
 */
export function useCanvasExtensionsSupported() {
  const appsSwitch = useCanvasAppsSwitch();
  const installed = useInstalledCanvasExtensionsQuery(
    appsSwitch.isCloud && appsSwitch.isOn,
  );

  if (!appsSwitch.isCloud) {
    return { isSupported: appsSwitch.isOn, isLoading: false };
  }
  return {
    isSupported:
      appsSwitch.isOn && !installed.isPending && installed.data !== null,
    isLoading: appsSwitch.isLoading || (appsSwitch.isOn && installed.isPending),
  };
}

interface UseCanvasExtensionsOptions {
  enabled?: boolean;
}

/** `data` is null when the cloud instance has Apps off for the organization. */
export function useCanvasExtensions(options: UseCanvasExtensionsOptions = {}) {
  const appsSwitch = useCanvasAppsSwitch();
  return useInstalledCanvasExtensionsQuery(
    (options.enabled ?? true) && appsSwitch.isOn,
  );
}
