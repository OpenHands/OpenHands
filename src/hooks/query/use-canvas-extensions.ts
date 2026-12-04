import { useQuery } from "@tanstack/react-query";
import CanvasExtensionsService, {
  isCanvasExtensionsUnsupportedError,
} from "#/api/canvas-extensions-service";
import { isNoBackend } from "#/api/backend-registry/active-store";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { CANVAS_EXTENSIONS_QUERY_KEYS } from "#/hooks/query/query-keys";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";

/** How often an open tab re-reads the organization's approved Apps. */
const CLOUD_REFETCH_INTERVAL_MS = 60_000;

/**
 * The installed Apps, or `null` when the instance has not turned Apps on for
 * the selected organization. A refusal is data rather than an error so that a
 * refetch keeps it instead of going back to loading.
 */
async function listInstalledUnlessRefused(): Promise<
  InstalledCanvasExtensionInfo[] | null
> {
  try {
    return await CanvasExtensionsService.listInstalled();
  } catch (error) {
    if (
      isCanvasExtensionsUnsupportedError(error) &&
      error.reason === "org-not-enabled"
    ) {
      return null;
    }
    throw error;
  }
}

function useInstalledCanvasExtensionsQuery(enabled: boolean) {
  const active = useActiveBackend();
  const connectionRevision = active.backend.connectionRevision ?? 0;

  return useQuery({
    queryKey: CANVAS_EXTENSIONS_QUERY_KEYS.installed(
      active.backend.id,
      active.orgId,
      connectionRevision,
    ),
    queryFn: listInstalledUnlessRefused,
    enabled,
    retry: false,
    staleTime: 0,
    refetchOnWindowFocus: true,
    // An App removed for the organization has to leave a tab that stays open,
    // and an organization the instance turns Apps on for gets them without a
    // reload.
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

/**
 * Whether the active backend may be asked for its Apps. A local Agent Server
 * owns its own Apps. A cloud backend serves the Apps approved for the selected
 * organization, and only when the instance turns them on (`enable_canvas_apps`).
 */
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
 * Whether the active backend serves Apps. A cloud instance can turn Apps on
 * for some organizations only: it refuses the list for the others, so a cloud
 * backend is supported once the selected organization's list is not refused.
 * `isLoading` is true until a cloud instance has answered both.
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

/**
 * The active backend's installed Apps. `data` is `null` when a cloud instance
 * has not turned Apps on for the selected organization.
 */
export function useCanvasExtensions(options: UseCanvasExtensionsOptions = {}) {
  const appsSwitch = useCanvasAppsSwitch();
  return useInstalledCanvasExtensionsQuery(
    (options.enabled ?? true) && appsSwitch.isOn,
  );
}
