import { useMarketplaceEntriesWithLocal } from "#/hooks/use-local-marketplace-entries";
import React from "react";
import { isExtensionPathVisible } from "#/components/features/skills/extensions-navigation";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { usePluginsMarketplaceCatalog } from "#/hooks/query/use-plugins-marketplace";
import { getTemplatesPageSpec } from "#/manifests/automation-interface";
import { getAutomationAvailability } from "#/utils/automation-catalog";
import {
  buildDefaultMarketplaceCatalog,
  DEFAULT_MARKETPLACE,
} from "#/utils/default-marketplace-catalog";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { CATALOG_KIND_PAGES, isLegacyCustomAutomation } from "./catalog-kinds";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";
import { useBundledEntryActions } from "./use-marketplace-entry-actions";

const BUNDLED_SOURCES: readonly MarketplaceSource[] = [DEFAULT_MARKETPLACE];

/**
 * The bundled catalog this backend offers: a kind where Customize offers its
 * page, and templates where the Templates page offers them.
 */
export function useBundledCatalog(): CatalogEntry[] {
  const { backend } = useActiveBackend();
  const { isSupported: appsSupported } = useCanvasExtensionsSupported();
  const { deploymentMode, builtInIntegrations } = useNativeGitIntegrations();
  const { data: pluginCatalog } = usePluginsMarketplaceCatalog();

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

  return React.useMemo(
    () =>
      buildDefaultMarketplaceCatalog().filter(
        (entry) =>
          !hiddenKinds.has(entry.kind) &&
          !isLegacyCustomAutomation(entry, true) &&
          !(entry.kind === "automation" && hiddenTemplates.has(entry.name)),
      ),
    [hiddenKinds, hiddenTemplates],
  );
}

/**
 * The OpenHands extensions catalog bundled with Canvas. Entry actions come
 * from useBundledEntryActions.
 */
export function BundledMarketplace() {
  const { actionFor, modals, isInstalled } = useBundledEntryActions();
  const catalog = useBundledCatalog();

  const cards = React.useMemo<MarketplaceCardEntry[]>(
    () => catalog.map((entry) => ({ ...entry, installed: isInstalled(entry) })),
    [catalog, isInstalled],
  );

  const entries = useMarketplaceEntriesWithLocal(cards);

  return (
    <>
      <MarketplaceHeader />
      <MarketplaceCatalogView
        entries={entries}
        sources={BUNDLED_SOURCES}
        actionFor={actionFor}
      />
      {modals}
    </>
  );
}
