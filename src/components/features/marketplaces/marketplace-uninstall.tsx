import React from "react";
import { useTranslation } from "react-i18next";
import { useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useUninstallPlugin } from "#/hooks/mutation/use-uninstall-plugin";
import { useUninstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useUninstallMarketplaceSkill } from "#/hooks/mutation/use-manage-marketplaces";
import { MARKETPLACES_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { I18nKey } from "#/i18n/declaration";
import {
  LOCAL_MARKETPLACE,
  type MarketplaceCardEntry,
} from "#/types/marketplaces";

interface Props {
  disabled?: boolean;
  entry: MarketplaceCardEntry;
  backTo: string;
}

export function MarketplaceUninstall({ entry, backTo, disabled }: Props) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend, orgId } = useActiveBackend();
  const client = useQueryClient();
  const canManageApps = useCanManageCanvasApps();
  const app = useUninstallCanvasExtension();
  const plugin = useUninstallPlugin();
  const skill = useUninstallMarketplaceSkill();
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
    default:
      return null;
  }
  const busy = app.isPending || skill.isPending || plugin.isPending;
  return (
    <>
      <BrandButton
        type="button"
        variant="secondary"
        startContent={<Trash2 className="size-4" aria-hidden />}
        testId="marketplace-item-uninstall"
        isDisabled={busy || disabled}
        onClick={() => setConfirming(true)}
      >
        {label}
      </BrandButton>
      {confirming && (
        <ConfirmationModal
          text={t(I18nKey.SETTINGS$APPS_UNINSTALL_CONFIRM, {
            name: entry.title,
          })}
          confirmText={label}
          isDestructive
          isConfirming={busy}
          onCancel={() => setConfirming(false)}
          onConfirm={uninstall}
        >
          <p className="text-sm text-tertiary-light">
            {t(I18nKey.MARKETPLACES$REMOVE_FILES, { backend: backend.name })}
          </p>
        </ConfirmationModal>
      )}
    </>
  );
}
