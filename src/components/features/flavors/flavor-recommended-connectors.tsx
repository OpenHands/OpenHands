import React from "react";
import { useTranslation } from "react-i18next";
import { Check, Plug } from "lucide-react";
import {
  INTEGRATION_CATALOG,
  type IntegrationCatalogEntry,
} from "@openhands/extensions/integrations";
import { BrandButton } from "#/components/features/settings/brand-button";
import { InstallServerModal } from "#/components/features/mcp-page/install-server-modal";
import { getActiveFlavor } from "#/flavors/registry";
import type { FlavorConnector } from "#/flavors/types";
import { useSettings } from "#/hooks/query/use-settings";
import { I18nKey } from "#/i18n/declaration";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  findInstalledEntryMatch,
  isMcpInstallableEntry,
} from "#/utils/mcp-marketplace-utils";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

interface RecommendedConnector extends FlavorConnector {
  entry: IntegrationCatalogEntry;
}

/**
 * The connectors the active flavor recommends, each with the app's existing
 * way to connect it. Shown on the flavor's home and first on its connectors
 * page; renders nothing where no flavor recommends any.
 */
export function FlavorRecommendedConnectors() {
  const { t } = useTranslation("openhands");
  const { data: settings } = useSettings();
  const [connecting, setConnecting] =
    React.useState<IntegrationCatalogEntry | null>(null);

  const flavor = getActiveFlavor();
  const connectors = (flavor?.recommendedConnectors ?? []).flatMap(
    (connector): RecommendedConnector[] => {
      const entry = INTEGRATION_CATALOG.find(({ id }) => id === connector.id);
      return entry ? [{ ...connector, entry }] : [];
    },
  );
  if (!flavor || connectors.length === 0) return null;

  const servers = flattenMcpConfig(getSettingsMcpConfig(settings));

  return (
    <section
      data-testid="flavor-recommended-connectors"
      className="flex w-full flex-col gap-2"
    >
      <h2 className="text-xs text-muted">
        {t(I18nKey.FLAVOR$RECOMMENDED_FOR, { flavor: t(flavor.nameKey) })}
      </h2>
      <ul className="divide-y divide-border rounded-xl border border-border bg-base-secondary">
        {connectors.map(({ id, descriptionKey, entry }) => {
          const isConnected = Boolean(findInstalledEntryMatch(entry, servers));
          return (
            <li
              key={id}
              data-testid={`flavor-connector-${id}`}
              className="flex items-center gap-3 px-4 py-3"
            >
              <span className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-tertiary text-muted">
                <Plug className="size-4" aria-hidden />
              </span>
              <span className="flex min-w-0 flex-1 flex-col">
                <span className="text-sm font-medium text-foreground">
                  {entry.name}
                </span>
                <span className="text-xs text-muted">{t(descriptionKey)}</span>
              </span>
              {isConnected ? (
                <span
                  className={cn(
                    "flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-xs",
                    statusToneBadgeClassName.success,
                  )}
                >
                  <Check className="size-3" aria-hidden />
                  {t(I18nKey.STATUS$CONNECTED)}
                </span>
              ) : null}
              {!isConnected && isMcpInstallableEntry(entry) ? (
                <BrandButton
                  type="button"
                  variant="secondary"
                  className="shrink-0"
                  onClick={() => setConnecting(entry)}
                >
                  {t(I18nKey.FLAVOR$CONNECT)}
                </BrandButton>
              ) : null}
              {!isConnected && !isMcpInstallableEntry(entry) ? (
                <span className="shrink-0 text-xs text-muted">
                  {t(I18nKey.FLAVOR$COMING_SOON)}
                </span>
              ) : null}
            </li>
          );
        })}
      </ul>
      {connecting ? (
        <InstallServerModal
          entry={connecting}
          existingServers={servers}
          onClose={() => setConnecting(null)}
        />
      ) : null}
    </section>
  );
}
