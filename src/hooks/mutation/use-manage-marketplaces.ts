import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import SkillsService from "#/api/skills-service";
import MarketplacesService from "#/api/marketplaces-service";
import {
  CANVAS_EXTENSIONS_QUERY_KEYS,
  MARKETPLACES_QUERY_KEYS,
  PLUGINS_QUERY_KEYS,
  SKILL_CATALOG_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import {
  displayApiErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import type {
  AddMarketplaceRequest,
  MarketplaceInstallKind,
  UpdateMarketplaceRequest,
} from "#/types/marketplaces";

/**
 * Refreshes the active backend's Marketplace catalog after a change made
 * outside the marketplace mutations (an uninstall, an MCP server edit).
 */
export function useInvalidateMarketplaceCatalog() {
  const queryClient = useQueryClient();
  const { backend, orgId } = useActiveBackend();
  return () =>
    queryClient.invalidateQueries({
      queryKey: MARKETPLACES_QUERY_KEYS.catalog(backend.id, orgId),
    });
}

/** Refreshes the marketplaces after a change and toasts a failure. */
function useMarketplaceMutation<TVariables, TResult>(
  mutationFn: (variables: TVariables) => Promise<TResult>,
  onSuccess?: () => void,
) {
  const queryClient = useQueryClient();
  const { t } = useTranslation("openhands");
  return useMutation({
    meta: { disableToast: true },
    mutationFn,
    onSuccess: () => {
      onSuccess?.();
      return queryClient.invalidateQueries({
        queryKey: MARKETPLACES_QUERY_KEYS.all,
      });
    },
    onError: (error) => displayApiErrorToast(error, t(I18nKey.ERROR$GENERIC)),
  });
}

export function useAddMarketplace() {
  return useMarketplaceMutation((request: AddMarketplaceRequest) =>
    MarketplacesService.add(request),
  );
}

export function useUpdateMarketplace() {
  return useMarketplaceMutation(
    ({ name, request }: { name: string; request: UpdateMarketplaceRequest }) =>
      MarketplacesService.update(name, request),
  );
}

export function useRemoveMarketplace() {
  return useMarketplaceMutation((name: string) =>
    MarketplacesService.remove(name),
  );
}

export function useRefreshMarketplace() {
  return useMarketplaceMutation((name: string) =>
    MarketplacesService.refresh(name),
  );
}

interface InstallEntryVariables {
  marketplace: string;
  kind: Exclude<MarketplaceInstallKind, "mcp">;
  name: string;
  force?: boolean;
}

/**
 * Install a skill, plugin or App; the agent-server refuses untrusted code.
 * MCP servers go through `useAddMcpServer` with a marketplace target, since
 * their form collects credentials first.
 */
export function useInstallMarketplaceEntry() {
  const queryClient = useQueryClient();
  const { t } = useTranslation("openhands");
  return useMarketplaceMutation(
    ({ marketplace, ...request }: InstallEntryVariables) =>
      MarketplacesService.installEntry(marketplace, request),
    () => {
      // What was installed shows on its own page.
      for (const queryKey of [
        ["skills"],
        SKILL_CATALOG_QUERY_KEYS.all,
        PLUGINS_QUERY_KEYS.installed,
        PLUGINS_QUERY_KEYS.marketplace,
        CANVAS_EXTENSIONS_QUERY_KEYS.all,
      ]) {
        void queryClient.invalidateQueries({ queryKey });
      }
      displaySuccessToast(t(I18nKey.MARKETPLACES$INSTALLED_TOAST));
    },
  );
}

export function useUninstallMarketplaceSkill() {
  const client = useQueryClient();
  return useMarketplaceMutation(
    (name: string) => SkillsService.uninstallSkill(name),
    () => {
      void client.invalidateQueries({ queryKey: ["skills"] });
      void client.invalidateQueries({ queryKey: SKILL_CATALOG_QUERY_KEYS.all });
    },
  );
}
