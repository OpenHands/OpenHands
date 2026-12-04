import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { InstallServerModal } from "#/components/features/mcp-page";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { usePluginsMarketplace } from "#/hooks/query/use-plugins-marketplace";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import { getAutomationAvailability } from "#/utils/automation-catalog";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import type { CatalogKind, MarketplaceCardEntry } from "#/types/marketplaces";
import { CATALOG_KIND_PAGES } from "./catalog-kinds";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";

function actionLabelKey(entry: MarketplaceCardEntry): I18nKey {
  if (entry.kind === "automation") return I18nKey.MARKETPLACES$ACTION_SET_UP;
  if (entry.installed === false) return I18nKey.MARKETPLACES$ACTION_INSTALL;
  return I18nKey.MARKETPLACES$ACTION_MANAGE;
}

/**
 * The OpenHands extensions catalog bundled with Canvas. Each kind keeps its
 * own install and management flow: an MCP server opens the MCP install form
 * here, plugins and Apps install in one click, and skills and templates open
 * their pages on that entry.
 */
export function BundledMarketplace() {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend } = useActiveBackend();
  const { isSupported: appsSupported } = useCanvasExtensionsSupported();
  const canManageApps = useCanManageCanvasApps();
  const { url: orgMcpSettingsUrl } = useCloudMcpSettingsUrl();
  const { deploymentMode, builtInIntegrations } = useNativeGitIntegrations();
  const { isInstalled, mcpServers, isReady } = useMarketplaceInstallState();
  const { data: pluginCatalog } = usePluginsMarketplace();
  const installPlugin = useInstallPlugin();
  const installApp = useInstallCanvasExtension();

  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);
  const [busyIds, setBusyIds] = React.useState<ReadonlySet<string>>(new Set());

  // Plugins and Apps are installed on the agent-server, which a Cloud backend
  // offers for Apps only when its instance serves them.
  const hiddenKinds = React.useMemo(() => {
    const hidden = new Set<CatalogKind>();
    if (backend.kind === "cloud") {
      hidden.add("plugin");
      if (!appsSupported) hidden.add("app");
    }
    return hidden;
  }, [backend.kind, appsSupported]);

  // Templates the Templates page never offers on this backend.
  const hiddenTemplates = React.useMemo(
    () =>
      getAutomationAvailability({ deploymentMode, builtInIntegrations }).hidden,
    [deploymentMode, builtInIntegrations],
  );

  const catalog = React.useMemo(
    () =>
      buildDefaultMarketplaceCatalog().filter(
        (entry) =>
          !hiddenKinds.has(entry.kind) &&
          !(entry.kind === "automation" && hiddenTemplates.has(entry.name)),
      ),
    [hiddenKinds, hiddenTemplates],
  );
  const entries = React.useMemo<MarketplaceCardEntry[]>(
    () => catalog.map((entry) => ({ ...entry, installed: isInstalled(entry) })),
    [catalog, isInstalled],
  );

  const track = (id: string, closePanel: () => void) => {
    setBusyIds((ids) => new Set(ids).add(id));
    return {
      onSuccess: closePanel,
      onSettled: () =>
        setBusyIds((ids) => {
          const next = new Set(ids);
          next.delete(id);
          return next;
        }),
    };
  };

  const handleAction = (
    entry: MarketplaceCardEntry,
    closePanel: () => void,
  ) => {
    if (entry.kind === "skill") {
      const query = new URLSearchParams({
        [SKILL_FILTER_QUERY_PARAM]: entry.name,
      });
      navigate(`${CATALOG_KIND_PAGES.skill}?${query}`);
      return;
    }
    if (entry.kind === "automation") {
      navigate(
        `${CATALOG_KIND_PAGES.automation}?${new URLSearchParams({ q: entry.title })}`,
      );
      return;
    }
    // Installed, or managed elsewhere: an organization's MCP servers live in
    // its settings, and only App managers install Apps on Cloud.
    if (
      entry.installed !== false ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(CATALOG_KIND_PAGES[entry.kind]);
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        closePanel();
        setMcpEntry(entry.manifest);
      }
      return;
    }
    if (entry.kind === "plugin") {
      // The agent-server's catalog has the coordinates it can install from.
      const served = pluginCatalog?.find(
        (plugin) => plugin.name === entry.name,
      );
      const source = served ?? entry.install_source;
      if (source) {
        installPlugin.mutate(
          {
            source: source.source,
            ref: source.ref,
            repo_path: source.repo_path,
          },
          track(entry.id, closePanel),
        );
      }
      return;
    }
    if (entry.kind === "app" && entry.install_source) {
      installApp.mutate(entry.install_source, track(entry.id, closePanel));
    }
  };

  return (
    <>
      <MarketplaceHeader />
      <MarketplaceCatalogView
        entries={entries}
        actionFor={(entry) => ({
          label: t(actionLabelKey(entry)),
          isBusy:
            busyIds.has(entry.id) || (entry.installed !== null && !isReady),
          onAction: (closePanel) => handleAction(entry, closePanel),
        })}
      />
      {mcpEntry && (
        <InstallServerModal
          entry={mcpEntry}
          existingServers={mcpServers}
          onClose={() => setMcpEntry(null)}
        />
      )}
    </>
  );
}
