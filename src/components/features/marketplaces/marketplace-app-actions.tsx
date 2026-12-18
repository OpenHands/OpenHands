import { useState, useEffect } from "react";
import { useTranslation } from "react-i18next";
import { ArrowUpRight, Power } from "lucide-react";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";
import { EnableCanvasAppModal } from "#/components/features/canvas-extensions/enable-canvas-app-modal";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useCanvasExtensions } from "#/hooks/query/use-canvas-extensions";
import { useSetCanvasExtensionEnabled } from "#/hooks/mutation/use-manage-canvas-extensions";
import { I18nKey } from "#/i18n/declaration";
import type { MarketplaceCardEntry } from "#/types/marketplaces";
import { MarketplaceUninstall } from "./marketplace-uninstall";

export function MarketplaceAppActions({
  entry,
  backTo,
}: {
  entry: MarketplaceCardEntry;
  backTo: string;
}) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend, orgId } = useActiveBackend();
  const { pages } = useCanvasExtensionsRuntime();
  const { data } = useCanvasExtensions();
  const app = data?.find((item) => item.name === entry.name);
  const page = pages.find((item) => item.extension.name === entry.name);
  const toggle = useSetCanvasExtensionEnabled();
  const [approving, setApproving] = useState(false);
  useEffect(
    () => setApproving(false),
    [backend.id, backend.connectionRevision, orgId, entry.id],
  );
  return (
    <div className="flex max-w-full flex-wrap items-center gap-2">
      {app?.enabled && page && (
        <BrandButton
          type="button"
          variant="primary"
          startContent={<ArrowUpRight className="size-4" aria-hidden />}
          onClick={() => navigate(page.href)}
        >
          {t(I18nKey.MARKETPLACES$OPEN_APP)}
        </BrandButton>
      )}
      {app && (
        <BrandButton
          type="button"
          variant={app.enabled ? "secondary" : "primary"}
          isDisabled={toggle.isPending}
          startContent={<Power className="size-4" aria-hidden />}
          onClick={() =>
            app.enabled
              ? toggle.mutate({ name: app.name, backend, enabled: false })
              : setApproving(true)
          }
        >
          {t(app.enabled ? I18nKey.COMMON$DISABLE : I18nKey.COMMON$ENABLE)}
        </BrandButton>
      )}
      <MarketplaceUninstall
        entry={entry}
        backTo={backTo}
        disabled={toggle.isPending}
      />
      {app && !app.enabled && approving && (
        <EnableCanvasAppModal
          extension={app}
          onClose={() => setApproving(false)}
        />
      )}
    </div>
  );
}
