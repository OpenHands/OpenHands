import { MarketplacesClient } from "@openhands/typescript-client/clients";
import { afterEach, describe, expect, it, vi } from "vitest";
import MarketplacesService from "#/api/marketplaces-service";

describe("MarketplacesService", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("passes each call to the published marketplaces client", async () => {
    const list = vi
      .spyOn(MarketplacesClient.prototype, "listMarketplaces")
      .mockResolvedValue(undefined as never);
    const catalog = vi
      .spyOn(MarketplacesClient.prototype, "getCatalog")
      .mockResolvedValue(undefined as never);
    const add = vi
      .spyOn(MarketplacesClient.prototype, "addMarketplace")
      .mockResolvedValue(undefined as never);
    const update = vi
      .spyOn(MarketplacesClient.prototype, "updateMarketplace")
      .mockResolvedValue(undefined as never);
    const remove = vi
      .spyOn(MarketplacesClient.prototype, "removeMarketplace")
      .mockResolvedValue(undefined as never);
    const refresh = vi
      .spyOn(MarketplacesClient.prototype, "refreshMarketplace")
      .mockResolvedValue(undefined as never);
    const install = vi
      .spyOn(MarketplacesClient.prototype, "installEntry")
      .mockResolvedValue(undefined as never);
    const request = { source: "github:acme/tools", trusted: false };

    await MarketplacesService.list();
    await MarketplacesService.getCatalog();
    await MarketplacesService.add(request);
    await MarketplacesService.update("acme", { trusted: true });
    await MarketplacesService.remove("acme");
    await MarketplacesService.refresh("acme");
    await MarketplacesService.installEntry("acme", {
      kind: "skill",
      name: "lint",
    });

    expect(list).toHaveBeenCalledWith();
    expect(catalog).toHaveBeenCalledWith();
    expect(add).toHaveBeenCalledWith(request);
    expect(update).toHaveBeenCalledWith("acme", { trusted: true });
    expect(remove).toHaveBeenCalledWith("acme");
    expect(refresh).toHaveBeenCalledWith("acme");
    expect(install).toHaveBeenCalledWith("acme", {
      kind: "skill",
      name: "lint",
    });
  });
});
