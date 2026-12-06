import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import ProviderConnectionsService from "#/api/provider-connections-service/provider-connections-service.api";
import { useCreateProviderConnection } from "#/hooks/mutation/use-create-provider-connection";
import { useUpdateProviderConnection } from "#/hooks/mutation/use-update-provider-connection";
import { useDeleteProviderConnection } from "#/hooks/mutation/use-delete-provider-connection";
import {
  CONFIG_MODELS_QUERY_KEYS,
  PROVIDER_CONNECTIONS_QUERY_KEYS,
} from "#/hooks/query/query-keys";

vi.mock("#/api/provider-connections-service/provider-connections-service.api");

const CONNECTION = {
  id: "conn-ollama",
  display_name: "Local Ollama",
  provider: "ollama",
  base_url: "http://127.0.0.1:11434",
  created_at: 1,
  updated_at: 2,
  api_key_set: true,
};

function createWrapper(queryClient: QueryClient) {
  function Wrapper({ children }: { children: React.ReactNode }) {
    return React.createElement(
      QueryClientProvider,
      { client: queryClient },
      children,
    );
  }
  return Wrapper;
}

describe("provider connection mutations invalidate model catalog cache", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(ProviderConnectionsService.create).mockResolvedValue(CONNECTION);
    vi.mocked(ProviderConnectionsService.update).mockResolvedValue(CONNECTION);
    vi.mocked(ProviderConnectionsService.delete).mockResolvedValue(CONNECTION);
  });

  it("invalidates config models when creating, updating, or deleting a connection", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
    const wrapper = createWrapper(queryClient);

    const { result: createHook } = renderHook(
      () => useCreateProviderConnection(),
      { wrapper },
    );
    await act(async () => {
      await createHook.current.mutateAsync({
        display_name: "Local Ollama",
        provider: "ollama",
        api_key: "ollama",
        base_url: "http://127.0.0.1:11434",
      });
    });

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: PROVIDER_CONNECTIONS_QUERY_KEYS.all,
    });
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: CONFIG_MODELS_QUERY_KEYS.all,
    });

    invalidateSpy.mockClear();

    const { result: updateHook } = renderHook(
      () => useUpdateProviderConnection(),
      { wrapper },
    );
    await act(async () => {
      await updateHook.current.mutateAsync({
        id: "conn-ollama",
        request: { base_url: "http://127.0.0.1:11434" },
      });
    });

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: CONFIG_MODELS_QUERY_KEYS.all,
    });

    invalidateSpy.mockClear();

    const { result: deleteHook } = renderHook(
      () => useDeleteProviderConnection(),
      { wrapper },
    );
    await act(async () => {
      await deleteHook.current.mutateAsync("conn-ollama");
    });

    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: CONFIG_MODELS_QUERY_KEYS.all,
    });
  });
});
