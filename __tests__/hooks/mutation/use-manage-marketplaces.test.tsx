import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import MarketplacesService from "#/api/marketplaces-service";
import {
  useInstallMarketplaceEntry,
  useRefreshMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import {
  CANVAS_EXTENSIONS_QUERY_KEYS,
  MARKETPLACES_QUERY_KEYS,
  PLUGINS_QUERY_KEYS,
  SKILL_CATALOG_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import * as toasts from "#/utils/custom-toast-handlers";

function setup() {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  });
  const invalidate = vi.spyOn(client, "invalidateQueries");
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
  const invalidatedKeys = () =>
    invalidate.mock.calls.map(([filters]) => filters?.queryKey);
  return { wrapper, invalidatedKeys };
}

describe("marketplace mutations", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("refreshes the marketplaces after a change", async () => {
    vi.spyOn(MarketplacesService, "refresh").mockResolvedValue({} as never);
    const { wrapper, invalidatedKeys } = setup();
    const { result } = renderHook(() => useRefreshMarketplace(), { wrapper });

    await result.current.mutateAsync("acme");

    expect(invalidatedKeys()).toEqual([MARKETPLACES_QUERY_KEYS.all]);
  });

  it("refreshes every page an install can show up on, and says so", async () => {
    vi.spyOn(MarketplacesService, "installEntry").mockResolvedValue();
    const success = vi.spyOn(toasts, "displaySuccessToast");
    const { wrapper, invalidatedKeys } = setup();
    const { result } = renderHook(() => useInstallMarketplaceEntry(), {
      wrapper,
    });

    await result.current.mutateAsync({
      marketplace: "acme",
      kind: "plugin",
      name: "hooky",
    });

    expect(invalidatedKeys()).toEqual(
      expect.arrayContaining([
        MARKETPLACES_QUERY_KEYS.all,
        ["skills"],
        SKILL_CATALOG_QUERY_KEYS.all,
        PLUGINS_QUERY_KEYS.installed,
        PLUGINS_QUERY_KEYS.marketplace,
        CANVAS_EXTENSIONS_QUERY_KEYS.all,
      ]),
    );
    expect(success).toHaveBeenCalledOnce();
  });

  it("toasts a failed install and refreshes nothing", async () => {
    vi.spyOn(MarketplacesService, "installEntry").mockRejectedValue(
      new Error("untrusted"),
    );
    const failure = vi.spyOn(toasts, "displayApiErrorToast");
    const { wrapper, invalidatedKeys } = setup();
    const { result } = renderHook(() => useInstallMarketplaceEntry(), {
      wrapper,
    });

    await expect(
      result.current.mutateAsync({
        marketplace: "acme",
        kind: "plugin",
        name: "hooky",
      }),
    ).rejects.toThrow("untrusted");

    expect(failure).toHaveBeenCalledOnce();
    expect(invalidatedKeys()).toEqual([]);
  });
});
