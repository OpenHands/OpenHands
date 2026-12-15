import { describe, expect, it, vi, afterEach, beforeEach } from "vitest";
import React from "react";
import { renderHook, waitFor, act } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useDeleteLlmProfile } from "#/hooks/mutation/use-delete-llm-profile";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import {
  AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS,
  LLM_PROFILES_QUERY_KEYS,
  SETTINGS_QUERY_KEYS,
} from "#/hooks/query/query-keys";

vi.mock("#/api/profiles-service/profiles-service.api");
vi.mock("#/api/settings-service/settings-service.api");
const updateDefaultAgentProfileMock = vi.hoisted(() => vi.fn());
vi.mock("#/hooks/mutation/sync-agent-profiles", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/mutation/sync-agent-profiles")
  >()),
  updateDefaultAgentProfile: updateDefaultAgentProfileMock,
}));

describe("useDeleteLlmProfile", () => {
  let queryClient: QueryClient;
  let wrapper: ({
    children,
  }: {
    children: React.ReactNode;
  }) => React.ReactElement;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        children,
      );
    vi.mocked(ProfilesService.listProfiles).mockResolvedValue({
      profiles: [],
      active_profile: null,
    } as never);
    updateDefaultAgentProfileMock.mockResolvedValue(undefined);
  });

  it("moves default to the profile that will become active, then deletes", async () => {
    vi.mocked(ProfilesService.listProfiles).mockResolvedValue({
      profiles: [
        { name: "old", api_key_set: true },
        { name: "keyless", api_key_set: false },
        { name: "keyed", api_key_set: true },
      ],
      active_profile: "old",
    } as never);
    vi.mocked(ProfilesService.deleteProfile).mockResolvedValue({
      name: "old",
      message: "Profile deleted",
    });

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });
    await act(async () => {
      await result.current.mutateAsync("old");
    });

    const [, change, options] = updateDefaultAgentProfileMock.mock.calls[0];
    expect(options).toEqual({ throwOnError: true });
    expect(change({ agent_kind: "openhands", llm_profile_ref: "old" })).toEqual(
      { llm_profile_ref: "keyed" },
    );
    expect(
      change({ agent_kind: "openhands", llm_profile_ref: "keyless" }),
    ).toBeNull();
    expect(
      updateDefaultAgentProfileMock.mock.invocationCallOrder[0],
    ).toBeLessThan(
      vi.mocked(ProfilesService.deleteProfile).mock.invocationCallOrder[0],
    );
  });

  it("leaves default as it was when the server refuses the delete", async () => {
    const original = {
      agent_kind: "openhands",
      llm_profile_ref: "A",
      available_llm_profile_refs: ["A"],
    };
    let storedDefault: Record<string, unknown> = { ...original };
    updateDefaultAgentProfileMock.mockImplementation(
      async (_client, change) => {
        storedDefault = { ...storedDefault, ...change(storedDefault) };
      },
    );
    vi.mocked(ProfilesService.listProfiles).mockResolvedValue({
      profiles: [
        { name: "A", api_key_set: true },
        { name: "B", api_key_set: true },
      ],
      active_profile: "A",
    } as never);
    const refusal = new Error(
      "LLM profile is referenced by 1 agent profile(s): reviewer",
    );
    vi.mocked(ProfilesService.deleteProfile).mockRejectedValue(refusal);

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });
    await act(async () => {
      await expect(result.current.mutateAsync("A")).rejects.toBe(refusal);
    });

    expect(storedDefault).toEqual(original);
  });

  afterEach(() => {
    queryClient.clear();
    vi.clearAllMocks();
  });

  it("calls ProfilesService.deleteProfile with name", async () => {
    vi.mocked(ProfilesService.deleteProfile).mockResolvedValue({
      name: "old-profile",
      message: "Profile deleted",
    });

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    await act(async () => {
      await result.current.mutateAsync("old-profile");
    });

    expect(ProfilesService.deleteProfile).toHaveBeenCalledWith("old-profile");
  });

  it("invalidates LLM_PROFILES_QUERY_KEYS.all on success", async () => {
    vi.mocked(ProfilesService.deleteProfile).mockResolvedValue({
      name: "deleted-profile",
      message: "Profile deleted",
    });

    queryClient.setQueryData(LLM_PROFILES_QUERY_KEYS.all, {
      profiles: [
        {
          name: "deleted-profile",
          model: "gpt-4",
          base_url: null,
          api_key_set: true,
        },
      ],
    });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
    const invalidateCacheSpy = vi.spyOn(SettingsService, "invalidateCache");

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    await act(async () => {
      await result.current.mutateAsync("deleted-profile");
    });

    // Verifies all three cache invalidations occur on success
    expect(invalidateCacheSpy).toHaveBeenCalled();
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: LLM_PROFILES_QUERY_KEYS.all,
    });
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS.all,
    });
    expect(invalidateSpy).toHaveBeenCalledWith({
      queryKey: SETTINGS_QUERY_KEYS.personal(),
    });
  });

  it("clears a deleted local title profile preference", async () => {
    vi.mocked(ProfilesService.deleteProfile).mockResolvedValue({
      name: "Titles",
      message: "Profile deleted",
    });
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      title_llm_profile: "Titles",
    } as never);

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    await act(async () => {
      await result.current.mutateAsync("Titles");
    });

    expect(SettingsService.saveSettings).toHaveBeenCalledWith({
      title_llm_profile: null,
    });
  });

  it("invalidates deleted profile and settings caches when title cleanup fails", async () => {
    vi.mocked(ProfilesService.deleteProfile).mockResolvedValue({
      name: "Titles",
      message: "Profile deleted",
    });
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      title_llm_profile: "Titles",
    } as never);
    vi.mocked(SettingsService.saveSettings).mockRejectedValueOnce(
      new Error("Settings unavailable"),
    );
    queryClient.setQueryData(LLM_PROFILES_QUERY_KEYS.all, {
      profiles: [{ name: "Titles" }],
    });
    queryClient.setQueryData(SETTINGS_QUERY_KEYS.personal(), {
      title_llm_profile: "Titles",
    });

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    await act(async () => {
      await expect(result.current.mutateAsync("Titles")).rejects.toThrow(
        "Settings unavailable",
      );
    });

    expect(
      queryClient.getQueryState(LLM_PROFILES_QUERY_KEYS.all)?.isInvalidated,
    ).toBe(true);
    expect(
      queryClient.getQueryState(SETTINGS_QUERY_KEYS.personal())?.isInvalidated,
    ).toBe(true);
    expect(SettingsService.invalidateCache).toHaveBeenCalled();
  });

  it("handles delete errors", async () => {
    const error = new Error("Profile not found");
    vi.mocked(ProfilesService.deleteProfile).mockRejectedValue(error);

    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    await expect(
      act(async () => {
        await result.current.mutateAsync("nonexistent-profile");
      }),
    ).rejects.toThrow("Profile not found");

    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });
  });
});
