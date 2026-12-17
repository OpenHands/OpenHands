import React from "react";
import { useTranslation } from "react-i18next";
import { useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useDeleteMcpServer } from "#/hooks/mutation/use-delete-mcp-server";
import { useUninstallPlugin } from "#/hooks/mutation/use-uninstall-plugin";
import { useUninstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useUninstallMarketplaceSkill } from "#/hooks/mutation/use-manage-marketplaces";
import { MARKETPLACES_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { I18nKey } from "#/i18n/declaration";
import {
  LOCAL_MARKETPLACE,
  type MarketplaceCardEntry,
} from "#/types/marketplaces";
import type { MCPServerConfig } from "#/types/mcp-server";
import { displayApiErrorToast } from "#/utils/custom-toast-handlers";
import {
  findInstalledEntryMatch,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";

interface Props {
  entry: MarketplaceCardEntry;
  servers: MCPServerConfig[];
  backTo: string;
}

export function MarketplaceUninstall({ entry, servers, backTo }: Props) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend, orgId } = useActiveBackend();
  const client = useQueryClient();
  const canManageApps = useCanManageCanvasApps();
  const orgMcp = useCloudMcpSettingsUrl();
  const app = useUninstallCanvasExtension();
  const plugin = useUninstallPlugin();
  const skill = useUninstallMarketplaceSkill();
  const mcp = useDeleteMcpServer();
  const [confirming, setConfirming] = React.useState(false);
  const local = entry.marketplace === LOCAL_MARKETPLACE;

  // Files discovered in .agents have no managed installation to remove.
  if (local && entry.kind !== "app") return null;

  const refresh = () => {
    void client.invalidateQueries({
      queryKey: MARKETPLACES_QUERY_KEYS.catalog(backend.id, orgId),
    });
    if (local) navigate(backTo, { replace: true });
    setConfirming(false);
  };
  const label = t(I18nKey.SETTINGS$PLUGINS_UNINSTALL);
  let target = entry.title;
  let uninstall: () => void;
  switch (entry.kind) {
    case "app":
      if (!canManageApps) return null;
      uninstall = () => app.mutate(entry.name, { onSuccess: refresh });
      break;
    case "plugin":
      if (backend.kind !== "local") return null;
      uninstall = () => plugin.mutate(entry.name, { onSuccess: refresh });
      break;
    case "skill":
      if (backend.kind !== "local") return null;
      uninstall = () =>
        skill.mutate(entry.name, { onSuccess: () => setConfirming(false) });
      break;
    case "mcp": {
      if (
        orgMcp.url ||
        orgMcp.isLoading ||
        !isIntegrationCatalogEntry(entry.manifest)
      )
        return null;
      const manifest = entry.manifest;
      const matches = servers.filter((server) =>
        findInstalledEntryMatch(manifest, [server]),
      );
      if (matches.length !== 1) return null;
      const server = matches[0];
      target = server.id;
      uninstall = () =>
        mcp.mutate(server, {
          onSuccess: refresh,
          onError: (error) =>
            displayApiErrorToast(error, t(I18nKey.ERROR$GENERIC)),
        });
      break;
    }
    default:
      return null;
  }
  const busy =
    app.isPending || skill.isPending || plugin.isPending || mcp.isPending;
  return (
    <>
      <BrandButton
        type="button"
        variant="secondary"
        startContent={<Trash2 className="size-4" aria-hidden />}
        testId="marketplace-item-uninstall"
        isDisabled={busy}
        onClick={() => setConfirming(true)}
      >
        {label}
      </BrandButton>
      {confirming && (
        <ConfirmationModal
          text={t(I18nKey.SETTINGS$APPS_UNINSTALL_CONFIRM, { name: target })}
          confirmText={label}
          isDestructive
          isConfirming={busy}
          onCancel={() => setConfirming(false)}
          onConfirm={uninstall}
        />
      )}
    </>
  );
}
