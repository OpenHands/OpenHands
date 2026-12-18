import React from "react";
import { Navigate } from "react-router";
import { HttpError } from "@openhands/typescript-client";
import type { MarketplaceSource } from "#/types/marketplaces";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { useMarketplaces } from "#/hooks/query/use-marketplaces";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";
import { LoadError } from "./catalog-errors";

interface MarketplaceLoadingProps {
  testId: string;
  className?: string;
}

/** A placeholder block while Marketplace data loads. */
export function MarketplaceLoading({
  testId,
  className = "h-24",
}: MarketplaceLoadingProps) {
  return (
    <div
      data-testid={testId}
      className={cn("animate-pulse rounded-2xl bg-tertiary", className)}
    />
  );
}

interface MarketplacePageShellProps {
  testId: string;
  children: React.ReactNode;
}

/**
 * A Marketplace page behind the Marketplace switch (see
 * useMarketplaceEnabled): MCP while it is off, and its content once it is on.
 */
export function MarketplacePageShell({
  testId,
  children,
}: MarketplacePageShellProps) {
  const marketplace = useMarketplaceEnabled();
  if (!marketplace.isLoading && !marketplace.isEnabled) {
    return <Navigate to="/mcp" replace />;
  }
  return (
    <div data-testid={testId} className="flex h-full lg:pl-10">
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          {marketplace.isEnabled ? children : null}
        </div>
      </main>
    </div>
  );
}

interface MarketplaceBackendSwitchProps {
  /** A local agent-server's marketplaces, with the repositories the user added. */
  renderServer: (marketplaces: MarketplaceSource[]) => React.ReactNode;
  /** The OpenHands extensions catalog bundled with Canvas. */
  renderBundled: () => React.ReactNode;
  loading: React.ReactNode;
}

/**
 * The catalog this backend can serve: a local agent-server's marketplaces,
 * or else the catalog bundled with Canvas (Cloud, and agent-servers without
 * the API).
 */
export function MarketplaceBackendSwitch({
  renderServer,
  renderBundled,
  loading,
}: MarketplaceBackendSwitchProps) {
  const { backend } = useActiveBackend();
  const marketplacesQuery = useMarketplaces();

  if (marketplacesQuery.data) return renderServer(marketplacesQuery.data);
  if (backend.kind === "local" && marketplacesQuery.isLoading) return loading;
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
  return renderBundled();
}
