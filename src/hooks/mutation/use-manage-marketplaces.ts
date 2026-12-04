import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import MarketplacesService from "#/api/marketplaces-service";
import {
  CANVAS_EXTENSIONS_QUERY_KEYS,
  MARKETPLACES_QUERY_KEYS,
  PLUGINS_QUERY_KEYS,
  SKILL_CATALOG_QUERY_KEYS,
} from "#/hooks/query/query-keys";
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

function useMarketplaceMutation<TVariables, TResult>(
  mutationFn: (variables: TVariables) => Promise<TResult>,
) {
  const queryClient = useQueryClient();
  const { t } = useTranslation("openhands");
  return useMutation({
    meta: { disableToast: true },
    mutationFn,
    onSuccess: () =>
      queryClient.invalidateQueries({ queryKey: MARKETPLACES_QUERY_KEYS.all }),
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
  return useMutation({
    meta: { disableToast: true },
    mutationFn: ({ marketplace, ...request }: InstallEntryVariables) =>
      MarketplacesService.installEntry(marketplace, request),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: MARKETPLACES_QUERY_KEYS.all,
      });
      void queryClient.invalidateQueries({ queryKey: ["skills"] });
      void queryClient.invalidateQueries({
        queryKey: SKILL_CATALOG_QUERY_KEYS.all,
      });
      void queryClient.invalidateQueries({
        queryKey: PLUGINS_QUERY_KEYS.installed,
      });
      void queryClient.invalidateQueries({
        queryKey: PLUGINS_QUERY_KEYS.marketplace,
      });
      void queryClient.invalidateQueries({
        queryKey: CANVAS_EXTENSIONS_QUERY_KEYS.all,
      });
      displaySuccessToast(t(I18nKey.MARKETPLACES$INSTALLED_TOAST));
    },
    onError: (error) => displayApiErrorToast(error, t(I18nKey.ERROR$GENERIC)),
  });
}
