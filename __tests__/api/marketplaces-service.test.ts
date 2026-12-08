import { AgentServerClient } from "@openhands/typescript-client/clients";
import { afterEach, describe, expect, it, vi } from "vitest";
import MarketplacesService from "#/api/marketplaces-service";

const CLONE_TIMEOUT = { timeoutSeconds: 120 };

function stub(method: "get" | "post" | "patch" | "delete") {
  return vi
    .spyOn(AgentServerClient.prototype, method)
    .mockResolvedValue(undefined as never);
}

describe("MarketplacesService", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("lists marketplaces and reads the combined catalog", async () => {
    const get = stub("get");

    await MarketplacesService.list();
    await MarketplacesService.getCatalog();

    expect(get.mock.calls).toEqual([
      ["/api/marketplaces"],
      ["/api/marketplaces/catalog", CLONE_TIMEOUT],
    ]);
  });

  it("gives every request that clones a repository the clone timeout", async () => {
    const post = stub("post");
    const request = { source: "github:acme/tools", trusted: false };

    await MarketplacesService.add(request);
    await MarketplacesService.refresh("acme");
    await MarketplacesService.installEntry("acme", {
      kind: "skill",
      name: "lint",
    });

    expect(post.mock.calls).toEqual([
      ["/api/marketplaces", request, CLONE_TIMEOUT],
      ["/api/marketplaces/acme/refresh", {}, CLONE_TIMEOUT],
      [
        "/api/marketplaces/acme/install",
        { kind: "skill", name: "lint" },
        CLONE_TIMEOUT,
      ],
    ]);
  });

  it("encodes the marketplace name in its path", async () => {
    const patch = stub("patch");
    const del = stub("delete");

    await MarketplacesService.update("a b/c", { trusted: true });
    await MarketplacesService.remove("a b/c");

    expect(patch).toHaveBeenCalledWith("/api/marketplaces/a%20b%2Fc", {
      trusted: true,
    });
    expect(del).toHaveBeenCalledWith("/api/marketplaces/a%20b%2Fc");
  });
});
