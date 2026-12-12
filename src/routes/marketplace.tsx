import { Navigate } from "react-router";
import { HttpError } from "@openhands/typescript-client";
import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import { LoadError } from "#/components/features/marketplaces/catalog-errors";
import { ServerMarketplace } from "#/components/features/marketplaces/server-marketplace";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { useMarketplaces } from "#/hooks/query/use-marketplaces";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

/**
 * The catalog this backend can serve: a local agent-server's marketplaces,
 * with the repositories the user added, or else the OpenHands extensions
 * catalog bundled with Canvas (Cloud, and agent-servers without the API).
 */
function MarketplaceContent() {
  const { backend } = useActiveBackend();
  const marketplacesQuery = useMarketplaces();

  if (marketplacesQuery.data) {
    return <ServerMarketplace marketplaces={marketplacesQuery.data} />;
  }
  if (backend.kind === "local" && marketplacesQuery.isLoading) {
    return (
      <div
        data-testid="marketplace-sources-loading"
        className="h-24 animate-pulse rounded-2xl bg-tertiary"
      />
    );
  }
  const { error } = marketplacesQuery;
  // Only an agent-server without the API (404) gets the bundled catalog; any
  // other failure would hide the user's marketplaces without saying why.
  if (error && !(error instanceof HttpError && error.status === 404)) {
    return (
      <LoadError
        testId="marketplace-sources-load-error"
        error={error}
        onRetry={() => marketplacesQuery.refetch()}
      />
    );
  }
  return <BundledMarketplace />;
}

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
          {marketplace.isEnabled ? <MarketplaceContent /> : null}
        </div>
      </main>
    </div>
  );
}
