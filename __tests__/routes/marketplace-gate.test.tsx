import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import MarketplacesService from "#/api/marketplaces-service";
import MarketplaceScreen from "#/routes/marketplace";
import MarketplaceItemScreen from "#/routes/marketplace-item";
import { mockMarketplaceFeature } from "../fixtures/marketplace-feature";

function openRoute(path: string) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/marketplace" element={<MarketplaceScreen />} />
          <Route
            path="/marketplace/:source/:kind/:name"
            element={<MarketplaceItemScreen />}
          />
          <Route path="/mcp" element={<div>MCP servers</div>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Marketplace direct links", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each(["/marketplace", "/marketplace/openhands-extensions/mcp/github"])(
    "waits for the switch and redirects %s without fetching a disabled catalog",
    async (path) => {
      mockMarketplaceFeature(false);
      const list = vi.spyOn(MarketplacesService, "list").mockResolvedValue([]);
      openRoute(path);
      expect(screen.queryByText("MCP servers")).toBeNull();
      expect(await screen.findByText("MCP servers")).toBeVisible();
      expect(list).not.toHaveBeenCalled();
    },
  );
});
