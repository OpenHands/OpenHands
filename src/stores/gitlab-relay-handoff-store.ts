import { create } from "zustand";
import type { GitLabBrokerAccess } from "#/api/conversation-service/agent-server-conversation-service.types";

/**
 * The GitLab relay choice a launch was made with. Carried in memory with the
 * launch (see `ConversationLaunch.gitlabRelay`) and handed back to the home
 * launcher on Edit, so a retry never silently goes direct.
 */
export interface GitLabRelayLaunchIntent {
  /** Backend + org + provider + repository selection the choice was for. */
  scopeKey: string;
  access: GitLabBrokerAccess;
  /** `git_provider_id` the availability probe returned at opt-in time. */
  gitProviderId: number | null;
  /**
   * Enterprise refused the relay (a coded `gitlab_relay_*` error). A retry
   * on this scope stops until the user makes an explicit choice.
   */
  rejected?: boolean;
}

interface GitLabRelayHandoffState {
  intent: GitLabRelayLaunchIntent | null;
  handOff: (intent: GitLabRelayLaunchIntent) => void;
  clear: () => void;
}

// In-memory only: survives the launcher's unmount/remount around a failed
// cloud launch's Edit, never persisted and never sent to the server.
export const useGitLabRelayHandoffStore = create<GitLabRelayHandoffState>(
  (set) => ({
    intent: null,
    handOff: (intent) => set({ intent: { ...intent } }),
    clear: () => set((state) => (state.intent ? { intent: null } : state)),
  }),
);
