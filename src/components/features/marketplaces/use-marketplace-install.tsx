import { useActiveBackend } from "#/contexts/active-backend-context";
import { useState, useEffect } from "react";
import { useTranslation } from "react-i18next";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useBusyIds } from "#/hooks/use-busy-ids";
import { useInstallMarketplaceEntry } from "#/hooks/mutation/use-manage-marketplaces";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import { I18nKey } from "#/i18n/declaration";

export function useMarketplaceInstall() {
  const { t } = useTranslation("openhands");
  const { isBusy, run } = useBusyIds();
  const mutation = useInstallMarketplaceEntry();
  const [pending, setPending] = useState<MarketplaceCardEntry | null>(null);
  const { backend, orgId } = useActiveBackend();
  useEffect(
    () => setPending(null),
    [backend.id, backend.connectionRevision, orgId],
  );
  function submit(entry: MarketplaceCardEntry, force: boolean) {
    const { kind, marketplace, name } = entry;
    if (kind === "automation" || kind === "mcp") return;
    run(
      entry.id,
      () => mutation.mutateAsync({ kind, marketplace, name, force }),
      force ? () => setPending(null) : undefined,
    );
  }
  function install(entry: MarketplaceCardEntry) {
    if (entry.install_state === "other_source") setPending(entry);
    else submit(entry, false);
  }
  const confirmation = pending && (
    <ConfirmationModal
      text={t(I18nKey.MARKETPLACES$REPLACE_CONFIRM, {
        name: pending.title,
        source: pending.marketplace,
      })}
      confirmText={t(I18nKey.MARKETPLACES$ACTION_REPLACE)}
      isDestructive
      isConfirming={isBusy(pending.id)}
      onCancel={() => setPending(null)}
      onConfirm={() => submit(pending, true)}
    >
      {pending.installed_from && (
        <p className="text-sm break-all">
          {t(I18nKey.MARKETPLACES$INSTALLED_FROM_OTHER, {
            source: pending.installed_from,
          })}
        </p>
      )}
      <p className="text-sm">{t(I18nKey.MARKETPLACES$REPLACE_WARNING)}</p>
    </ConfirmationModal>
  );
  return { install, isBusy, confirmation };
}
