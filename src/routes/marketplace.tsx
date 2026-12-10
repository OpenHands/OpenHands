import { Navigate } from "react-router";
import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

/**
 * Customize's one place to browse everything a marketplace ships, behind the
 * Marketplace switch (see useMarketplaceEnabled). With the switch on,
 * Customize is just this page, so it has no Customize menu.
 */
export default function MarketplaceScreen() {
  const marketplace = useMarketplaceEnabled();
  if (!marketplace.isLoading && !marketplace.isEnabled) {
    return <Navigate to="/mcp" replace />;
  }
  return (
    <div data-testid="marketplace-screen" className="flex h-full lg:pl-10">
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          {marketplace.isEnabled ? <BundledMarketplace /> : null}
        </div>
      </main>
    </div>
  );
}
