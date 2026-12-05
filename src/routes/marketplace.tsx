import { Navigate } from "react-router";
import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import {
  ExtensionsCompactNavigation,
  ExtensionsNavigation,
} from "#/components/features/skills/extensions-navigation";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

/**
 * Customize's one place to browse everything a marketplace ships, behind the
 * Marketplace switch (see useMarketplaceEnabled).
 */
export default function MarketplaceScreen() {
  const marketplace = useMarketplaceEnabled();
  if (!marketplace.isLoading && !marketplace.isEnabled) {
    return <Navigate to="/mcp" replace />;
  }
  return (
    <div
      data-testid="marketplace-screen"
      className="flex h-full gap-4 lg:gap-10 lg:pl-10"
    >
      <ExtensionsNavigation />
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          <ExtensionsCompactNavigation />
          {marketplace.isEnabled ? <BundledMarketplace /> : null}
        </div>
      </main>
    </div>
  );
}
