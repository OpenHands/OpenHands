import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import {
  CustomServerEditor,
  InstallServerModal,
} from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { isExtensionPathVisible } from "#/components/features/skills/extensions-navigation";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { usePluginsMarketplaceCatalog } from "#/hooks/query/use-plugins-marketplace";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { useBusyIds } from "#/hooks/use-busy-ids";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { getTemplatesPageSpec } from "#/manifests/automation-interface";
import { getAutomationAvailability } from "#/utils/automation-catalog";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { LEGACY_CUSTOM_AUTOMATION_ID } from "#/manifests/manifest-sources";

import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import type { CatalogKind, MarketplaceCardEntry } from "#/types/marketplaces";
import {
  CATALOG_KIND_PAGES,
  catalogActionLabelKey,
  catalogEntryPath,
} from "./catalog-kinds";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";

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
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { data: pluginCatalog } = usePluginsMarketplaceCatalog();
  const installPlugin = useInstallPlugin();
  const installApp = useInstallCanvasExtension();

  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);
  const [showCustomEditor, setShowCustomEditor] = React.useState(false);
  const { isBusy, run } = useBusyIds();

  // A kind is offered where Customize offers its page; templates need the
  // automation service's Templates page, which not every deployment serves.
  const hiddenKinds = React.useMemo(() => {
    const visibility = {
      isCloudBackend: backend.kind === "cloud",
      areAppsSupported: appsSupported,
      isMarketplaceEnabled: true,
    };
    const hidden = new Set(
      (Object.keys(CATALOG_KIND_PAGES) as CatalogKind[]).filter(
        (kind) => !isExtensionPathVisible(CATALOG_KIND_PAGES[kind], visibility),
      ),
    );
    if (!getTemplatesPageSpec()) hidden.add("automation");
    // The operator turned the public catalog off; it is where these come from.
    if (pluginCatalog?.disabled) hidden.add("plugin");
    return hidden;
  }, [backend.kind, appsSupported, pluginCatalog?.disabled]);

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
          !(
            entry.kind === "automation" &&
            (hiddenTemplates.has(entry.name) ||
              entry.name === LEGACY_CUSTOM_AUTOMATION_ID)
          ),
      ),
    [hiddenKinds, hiddenTemplates],
  );
  const entries = React.useMemo<MarketplaceCardEntry[]>(
    () => catalog.map((entry) => ({ ...entry, installed: isInstalled(entry) })),
    [catalog, isInstalled],
  );

  const handleAction = (
    entry: MarketplaceCardEntry,
    closePanel: () => void,
  ) => {
    // Skills and templates are not installed here; the rest is installed, or
    // managed elsewhere: an organization's MCP servers live in its settings,
    // and only App managers install Apps on Cloud.
    if (
      entry.installed !== false ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(catalogEntryPath(entry, unifiedAgentProfilesAvailable));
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
      const served = pluginCatalog?.plugins.find(
        (plugin) => plugin.name === entry.name,
      );
      const source = served ?? entry.install_source;
      if (source) {
        run(
          entry.id,
          () =>
            installPlugin.mutateAsync({
              source: source.source,
              ref: source.ref,
              repo_path: source.repo_path,
            }),
          closePanel,
        );
      }
      return;
    }
    if (entry.kind === "app" && entry.install_source) {
      const installSource = entry.install_source;
      run(entry.id, () => installApp.mutateAsync(installSource), closePanel);
    }
  };

  return (
    <>
      <MarketplaceHeader
        action={
          // Customize is just the Marketplace with the switch on, so the
          // custom-server entry from the MCP page must live here too —
          // unless an organization's servers are managed in its settings.
          orgMcpSettingsUrl ? undefined : (
            <BrandButton
              type="button"
              variant="secondary"
              testId="mcp-add-custom-server"
              className="flex-shrink-0 whitespace-nowrap"
              onClick={() => setShowCustomEditor(true)}
            >
              {t(I18nKey.MCP$ADD_CUSTOM)}
            </BrandButton>
          )
        }
      />
      <MarketplaceCatalogView
        entries={entries}
        actionFor={(entry) => ({
          label: t(catalogActionLabelKey(entry)),
          isBusy:
            isBusy(entry.id) ||
            (entry.installed !== null && !isReady) ||
            // Until the agent-server says whether its catalog is turned off.
            (entry.kind === "plugin" && !pluginCatalog),
          onAction: (closePanel) => handleAction(entry, closePanel),
        })}
      />
      {showCustomEditor && (
        <CustomServerEditor
          server={{ id: "", type: "sse" }}
          existingServers={mcpServers}
          onClose={() => setShowCustomEditor(false)}
        />
      )}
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
