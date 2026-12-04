import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import {
  ExtensionsCompactNavigation,
  ExtensionsNavigation,
} from "#/components/features/skills/extensions-navigation";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

/** Customize's one place to browse everything a marketplace ships. */
export default function MarketplaceScreen() {
  return (
    <div
      data-testid="marketplace-screen"
      className="flex h-full gap-4 lg:gap-10 lg:pl-10"
    >
      <ExtensionsNavigation />
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          <ExtensionsCompactNavigation />
          <BundledMarketplace />
        </div>
      </main>
    </div>
  );
}
