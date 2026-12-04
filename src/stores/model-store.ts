import { create } from "zustand";
import { devtools } from "zustand/middleware";
import { randomUUID } from "#/utils/random-uuid";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";

export interface ModelSwitchDetails {
  id?: string;
  initiator?: "user" | "agent" | "router";
  reason?: string | null;
}

/**
 * A model picked on Home before the first message: one launch from that
 * backend/org runs the active Agent Profile with this LLM profile. Nothing is
 * saved, so the launch after it uses the profile's own LLM again.
 */
export interface HomeModelPick {
  backendId: string;
  orgId: string | null;
  profileName: string;
}

export interface ModelListEntry extends ModelSwitchDetails {
  id: string;
  /**
   * Id of the chat event after which this entry should render, or `null` to
   * pin it to the top of the chat history (no rendered events at the time
   * of /model).
   */
  anchorEventId: string | null;
  profiles: ProfileInfo[];
  switchedTo?: string;
}

/**
 * A historical switch to seed via `seedSwitches`. `id` must be stable across
 * reloads (derived from the source observation event id) so re-seeding the
 * same loaded history is idempotent.
 */
export interface SeededSwitch extends ModelSwitchDetails {
  id: string;
  anchorEventId: string | null;
  profileName: string;
}

interface ModelState {
  entriesByConversation: Record<string, ModelListEntry[]>;
  /**
   * Most-recently-switched profile name per conversation. Updated by
   * `recordSwitch` so the UI (button label, popover check mark) reflects the
   * new selection instantly, before the conversation refetch from the agent
   * server lands.
   */
  activeProfileByConversation: Record<string, string>;
  /**
   * The Home model pick for the next Home launch. Written only by the Home
   * launcher's picker and `/model NAME`; read and consumed only by
   * `HomeChatLauncher`, which moves it to `homeModelPickByTask` for a Cloud
   * start task. See `#/stores/home-model-pick`.
   */
  homeModelPick: HomeModelPick | null;
  /**
   * Home picks reserved by accepted Cloud start tasks, keyed `task-{id}`.
   * Released when the task is READY; a failed task's Edit restores it as the
   * Home pick so the retry runs on the same model.
   */
  homeModelPickByTask: Record<string, HomeModelPick>;
}

interface ModelActions {
  show: (
    conversationId: string,
    anchorEventId: string | null,
    profiles: ProfileInfo[],
  ) => void;
  recordSwitch: (
    conversationId: string,
    anchorEventId: string | null,
    profileName: string,
    details?: ModelSwitchDetails,
  ) => void;
  /**
   * Seeds "Switched to" entries reconstructed from loaded history. Skips any
   * whose `id` is already present, so it can run on every history (re)load
   * without duplicating, and it preserves live-recorded entries.
   */
  seedSwitches: (conversationId: string, switches: SeededSwitch[]) => void;
  /**
   * Sets the optimistic active-profile entry for a conversation without
   * appending a chat entry — the reload/history path re-derives the stamp
   * from past SwitchLLM observations, which seed their chat entries through
   * `seedSwitches` instead of `recordSwitch`.
   */
  setActiveProfile: (conversationId: string, profileName: string) => void;
  /** Drops only the optimistic active-profile entry for a conversation. */
  clearActiveProfile: (conversationId: string) => void;
  setHomeModelPick: (pick: HomeModelPick | null) => void;
  setHomeModelPickForTask: (
    taskConversationId: string,
    pick: HomeModelPick | null,
  ) => void;
  clear: (conversationId: string) => void;
  clearAll: () => void;
}

type ModelStore = ModelState & ModelActions;

const appendEntry = (
  state: ModelState,
  conversationId: string,
  entry: ModelListEntry,
): Pick<ModelState, "entriesByConversation"> => ({
  entriesByConversation: {
    ...state.entriesByConversation,
    [conversationId]: [
      ...(state.entriesByConversation[conversationId] ?? []),
      entry,
    ],
  },
});

export const useModelStore = create<ModelStore>()(
  devtools(
    (set) => ({
      entriesByConversation: {},
      activeProfileByConversation: {},
      homeModelPick: null,
      homeModelPickByTask: {},
      show: (conversationId, anchorEventId, profiles) =>
        set((s) =>
          appendEntry(s, conversationId, {
            id: randomUUID(),
            anchorEventId,
            profiles,
          }),
        ),
      recordSwitch: (
        conversationId,
        anchorEventId,
        profileName,
        details = {},
      ) =>
        set((s) => ({
          ...(details.id &&
          s.entriesByConversation[conversationId]?.some(
            (entry) => entry.id === details.id,
          )
            ? {}
            : appendEntry(s, conversationId, {
                ...details,
                id: details.id ?? randomUUID(),
                initiator: details.initiator ?? "user",
                anchorEventId,
                profiles: [],
                switchedTo: profileName,
              })),
          activeProfileByConversation: {
            ...s.activeProfileByConversation,
            [conversationId]: profileName,
          },
        })),
      seedSwitches: (conversationId, switches) =>
        set((s) => {
          const existing = s.entriesByConversation[conversationId] ?? [];
          const existingIds = new Set(existing.map((e) => e.id));
          const additions = switches
            .filter((sw) => !existingIds.has(sw.id))
            .map((sw): ModelListEntry => ({
              id: sw.id,
              anchorEventId: sw.anchorEventId,
              profiles: [],
              switchedTo: sw.profileName,
              initiator: sw.initiator,
              reason: sw.reason,
            }));
          if (additions.length === 0) return s;
          return {
            entriesByConversation: {
              ...s.entriesByConversation,
              [conversationId]: [...existing, ...additions],
            },
          };
        }),
      setActiveProfile: (conversationId, profileName) =>
        set((s) => ({
          activeProfileByConversation: {
            ...s.activeProfileByConversation,
            [conversationId]: profileName,
          },
        })),
      clearActiveProfile: (conversationId) =>
        set((s) => {
          if (!(conversationId in s.activeProfileByConversation)) return s;
          const activeProfileByConversation = {
            ...s.activeProfileByConversation,
          };
          delete activeProfileByConversation[conversationId];
          return { activeProfileByConversation };
        }),
      setHomeModelPick: (pick) => set({ homeModelPick: pick }),
      setHomeModelPickForTask: (taskConversationId, pick) =>
        set((s) => {
          const homeModelPickByTask = { ...s.homeModelPickByTask };
          if (pick) homeModelPickByTask[taskConversationId] = pick;
          else delete homeModelPickByTask[taskConversationId];
          return { homeModelPickByTask };
        }),
      clear: (conversationId) =>
        set((s) => {
          const entriesByConversation = { ...s.entriesByConversation };
          delete entriesByConversation[conversationId];
          const activeProfileByConversation = {
            ...s.activeProfileByConversation,
          };
          delete activeProfileByConversation[conversationId];
          return { entriesByConversation, activeProfileByConversation };
        }),
      clearAll: () =>
        set({
          entriesByConversation: {},
          activeProfileByConversation: {},
          homeModelPick: null,
          homeModelPickByTask: {},
        }),
    }),
    { name: "ModelStore" },
  ),
);
