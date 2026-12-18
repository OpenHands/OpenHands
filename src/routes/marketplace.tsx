import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import {
  MarketplaceBackendSwitch,
  MarketplaceLoading,
  MarketplacePageShell,
} from "#/components/features/marketplaces/marketplace-page";
import { ServerMarketplace } from "#/components/features/marketplaces/server-marketplace";

/**
 * Customize's one place to browse everything a marketplace ships, behind the
 * Marketplace switch (see useMarketplaceEnabled). With the switch on,
 * Customize is just this page, so it has no Customize menu.
 */
export default function MarketplaceScreen() {
  return (
    <MarketplacePageShell testId="marketplace-screen">
      <MarketplaceBackendSwitch
        renderServer={(marketplaces) => (
          <ServerMarketplace marketplaces={marketplaces} />
        )}
        renderBundled={() => <BundledMarketplace />}
        loading={<MarketplaceLoading testId="marketplace-sources-loading" />}
      />
    </MarketplacePageShell>
  );
}
