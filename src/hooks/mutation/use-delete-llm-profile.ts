import { useMutation, useQueryClient } from "@tanstack/react-query";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import {
  AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS,
  LLM_PROFILES_QUERY_KEYS,
  SETTINGS_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import {
  llmProfileMovedOff,
  type ProfileChange,
  updateDefaultAgentProfile,
} from "#/hooks/mutation/sync-agent-profiles";

/**
 * `default` follows the active LLM profile, and the server refuses to delete
 * one an agent profile still uses: move `default` to the profile that will
 * become active first. The only profile left stays, since `default` needs one.
 * Returns the change that moves `default` back, for when the delete is refused.
 */
async function moveDefaultOffLlmProfile(
  queryClient: ReturnType<typeof useQueryClient>,
  name: string,
): Promise<ProfileChange | null> {
  if (getActiveBackend().backend.kind !== "local") return null;
  let profiles: Awaited<
    ReturnType<typeof ProfilesService.listProfiles>
  >["profiles"] = [];
  try {
    profiles = (await ProfilesService.listProfiles())?.profiles ?? [];
  } catch {
    // Without the list the delete still runs; the server explains a refusal.
  }
  const remaining = profiles.filter((profile) => profile.name !== name);
  const next = remaining.find((profile) => profile.api_key_set) ?? remaining[0];
  if (!next) return null;
  const moved: { back?: ProfileChange } = {};
  await updateDefaultAgentProfile(
    queryClient,
    (profile) => {
      const changes = llmProfileMovedOff(name, next.name)(profile);
      if (changes && profile.agent_kind === "openhands") {
        const { llm_profile_ref, available_llm_profile_refs } = profile;
        moved.back = () => ({ llm_profile_ref, available_llm_profile_refs });
      }
      return changes;
    },
    { throwOnError: true },
  );
  return moved.back ?? null;
}

export function useDeleteLlmProfile() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (name: string) => {
      const moveBack = await moveDefaultOffLlmProfile(queryClient, name);
      try {
        return await ProfilesService.deleteProfile(name);
      } catch (error) {
        if (moveBack) await updateDefaultAgentProfile(queryClient, moveBack);
        throw error;
      }
    },
    onSuccess: async (_response, name) => {
      try {
        if (getActiveBackend().backend.kind === "local") {
          // Best-effort: the mutation acts on profiles, not saved settings.
          const settings = await Promise.resolve(
            SettingsService.getSettings?.(),
          ).catch(() => undefined);
          if (settings?.title_llm_profile === name) {
            await SettingsService.saveSettings({ title_llm_profile: null });
          }
        }
      } finally {
        // Invalidate the SettingsService internal cache so getSettingsForConversation
        // fetches fresh settings after the profile is deleted (backend may have
        // deactivated it or reset agent_settings.llm)
        SettingsService.invalidateCache();
        await queryClient.invalidateQueries({
          queryKey: LLM_PROFILES_QUERY_KEYS.all,
        });
        await queryClient.invalidateQueries({
          queryKey: AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS.all,
        });
        // Use personal() scope for consistency with other settings hooks
        await queryClient.invalidateQueries({
          queryKey: SETTINGS_QUERY_KEYS.personal(),
        });
      }
    },
    // Consumers handle errors with try-catch and manual toasts; disable global toast
    meta: { disableToast: true },
  });
}
