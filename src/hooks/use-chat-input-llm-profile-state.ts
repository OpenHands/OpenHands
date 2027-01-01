import { useCallback, useEffect, useMemo } from "react";
import { useIsMutating, useQuery, useQueryClient } from "@tanstack/react-query";
import { WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME } from "#/api/agent-profiles-service/agent-profiles-service.api";
import {
  getStoredConversationMetadata,
  mergeStoredConversationMetadata,
} from "#/api/conversation-metadata-store";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  llmProfileMirrored,
  updateAgentProfile,
} from "#/hooks/mutation/sync-agent-profiles";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { useIsJudgeLlmProfile } from "#/hooks/use-project-profiles";
import type { ProfileInfo } from "@openhands/typescript-client";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import {
  CONFIG_CACHE_OPTIONS,
  CONVERSATION_CONFIGURATION_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";
import { SWITCH_LLM_PROFILE_MUTATION_KEY } from "#/hooks/mutation/use-switch-llm-profile";
import { useModelStore } from "#/stores/model-store";

// Tracks the `(backendId, orgId)` for which a home-page LLM profile pick is
// pending before the first message. Read and cleared only by `HomeChatLauncher`
// (so non-home `useCreateConversation` callers neither consume nor are affected
// by it), and keyed by backend + org so a pick on one environment never carries
// over to another.
let pendingHomePickKey: string | null = null;

const toHomePickKey = (
  backendId: string,
  orgId: string | null | undefined,
): string => JSON.stringify([backendId, orgId ?? null]);

/**
 * Whether a profile's saved model id and the conversation's reported running
 * model (`llm_model`) name the same model.
 *
 * A profile stores the model id exactly as configured — the bare id the user
 * picked (`gpt-6.2-sol`) or a qualified route (`openai/gpt-4o`). The agent
 * server reports the running model as the LiteLLM-style route it resolved,
 * which can carry a leading provider segment the profile's saved id lacks:
 * a profile saved with `gpt-6.2-sol` runs as `openai/gpt-6.2-sol` (#20053).
 * Comparing by exact string equality then rejects the profile the
 * conversation is actually running, so the picker falls back to the
 * "Select a model" placeholder and the repair effect rewrites a valid
 * `active_profile` stamp.
 *
 * The bridge is deliberately one-directional: exactly one leading segment of
 * the reported route may be dropped, and only when the remaining route equals
 * the profile's saved id in full. The profile's own id is never stripped:
 * `azure/gpt-6.2-sol` does not match `openai/gpt-6.2-sol`. A route match alone
 * does not identify the profile or credentials used by the server.
 */
const isSameRunningModel = (
  profileModel: string | null | undefined,
  runningModel: string | null | undefined,
): boolean => {
  if (!profileModel || !runningModel) return false;
  if (profileModel === runningModel) return true;
  const providerSeparatorIndex = runningModel.indexOf("/");
  if (providerSeparatorIndex <= 0) return false;
  return runningModel.slice(providerSeparatorIndex + 1) === profileModel;
};

/**
 * Finds a profile by the reported running model route.
 *
 * Prefer the exact route over a bridged match, regardless of list order.
 * This is a fallback when no higher-priority selection resolves the profile;
 * it does not establish profile identity.
 */
const findProfileForRunningModel = (
  profiles: ProfileInfo[],
  runningModel: string | null | undefined,
  fallbackProfiles: ProfileInfo[] = [],
): ProfileInfo | undefined => {
  if (!runningModel) return undefined;
  return (
    profiles.find((p) => p.model === runningModel) ??
    fallbackProfiles.find((p) => p.model === runningModel) ??
    profiles.find((p) => isSameRunningModel(p.model, runningModel)) ??
    fallbackProfiles.find((p) => isSameRunningModel(p.model, runningModel))
  );
};

export function markHomeModelPick(
  backendId: string,
  orgId?: string | null,
): void {
  pendingHomePickKey = toHomePickKey(backendId, orgId);
}

export function hasPendingHomeModelPick(
  backendId: string,
  orgId?: string | null,
): boolean {
  return pendingHomePickKey === toHomePickKey(backendId, orgId);
}

export function clearPendingHomeModelPick(
  backendId?: string,
  orgId?: string | null,
): void {
  if (
    backendId === undefined ||
    pendingHomePickKey === toHomePickKey(backendId, orgId)
  ) {
    pendingHomePickKey = null;
  }
}

function normalizeRouteValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function profileFromRoute(route: {
  name?: unknown;
  model?: unknown;
}): ProfileInfo | null {
  const name = normalizeRouteValue(route.name);
  if (!name) return null;
  return {
    name,
    model: normalizeRouteValue(route.model),
    base_url: null,
    api_key_set: true,
  };
}

function profileForRoute(
  allProfiles: ProfileInfo[],
  route: { name?: unknown; model?: unknown },
): ProfileInfo | null {
  const routeName = normalizeRouteValue(route.name);
  if (!routeName) return null;
  return (
    allProfiles.find((profile) => profile.name === routeName) ??
    profileFromRoute(route)
  );
}

function profileForActiveLlm(
  allProfiles: ProfileInfo[],
  /** The profiles a conversation may be named after by its model alone. */
  namedByModel: ProfileInfo[],
  activeProfileName: string | null | undefined,
  model: string | null | undefined,
  fallbackProfileName: string | null | undefined,
): ProfileInfo | null {
  const activeProfile = activeProfileName
    ? allProfiles.find((profile) => profile.name === activeProfileName)
    : undefined;
  if (
    activeProfile &&
    (!model || isSameRunningModel(activeProfile.model, model))
  ) {
    return activeProfile;
  }
  if (model) {
    // With no valid stamp, look for an exact match before using the bridge.
    // The list's active profile only breaks ties between bridged matches.
    const bridgedFallback = fallbackProfileName
      ? namedByModel.find(
          (profile) =>
            profile.name === fallbackProfileName &&
            isSameRunningModel(profile.model, model),
        )
      : undefined;
    return (
      namedByModel.find((profile) => profile.model === model) ??
      bridgedFallback ??
      namedByModel.find((profile) =>
        isSameRunningModel(profile.model, model),
      ) ?? {
        // A route-only row is not evidence that a missing or conflicting
        // named profile is running.
        name: model,
        model,
        base_url: null,
        api_key_set: true,
      }
    );
  }
  return fallbackProfileName
    ? (allProfiles.find((profile) => profile.name === fallbackProfileName) ??
        null)
    : null;
}

function filterProfilesForAgentAccess(
  allProfiles: ProfileInfo[],
  activeAgentProfile:
    | {
        agent_kind: string;
        llm_profile_ref: string | null;
        available_llm_profile_refs?: string[] | "all" | null;
      }
    | null
    | undefined,
): ProfileInfo[] {
  if (activeAgentProfile?.agent_kind !== "openhands") {
    return allProfiles;
  }
  if (
    activeAgentProfile.available_llm_profile_refs == null ||
    activeAgentProfile.available_llm_profile_refs === "all"
  ) {
    return allProfiles;
  }
  const allowed = new Set<string>();
  if (Array.isArray(activeAgentProfile.available_llm_profile_refs)) {
    activeAgentProfile.available_llm_profile_refs.forEach((ref) =>
      allowed.add(ref),
    );
  }
  if (activeAgentProfile.llm_profile_ref) {
    allowed.add(activeAgentProfile.llm_profile_ref);
  }
  return allProfiles.filter((profile) => allowed.has(profile.name));
}

export interface ChatInputLlmProfileState {
  profiles: ProfileInfo[];
  /** The LLM profile the running conversation is currently using. */
  currentProfileName: string | null;
  /** That profile's model id (for the tooltip / subtitle). */
  currentProfileModel: string | null;
  isLoading: boolean;
  isSwitching: boolean;
  /**
   * Whether picking a profile here would actually land. False on a cloud
   * start-task route; the surfaces still name the active profile, they just
   * drop the selectable rows.
   */
  canSwitchProfile: boolean;
  /**
   * Switch the LLM profile: live via `/switch_profile` inside a conversation.
   * On the home page it becomes the active agent profile's LLM, which for a
   * local `default` means activating it (see {@link useSwitchLlmProfile}). A
   * cloud member's home pick, and any cloud pick that would activate, is held
   * for the next home launch instead.
   */
  selectProfile: (profileName: string) => void;
}

/**
 * Backs the OpenHands LLM-profile switcher pill, both on the home page (where
 * it shows and sets the LLM the active agent profile launches with) and
 * inside a conversation (live swap). The ACP analog is
 * {@link useChatInputModelState}. Mirrors the former SwitchProfileButton's
 * resolution priority so a switch is reflected instantly.
 */
export function useChatInputLlmProfileState(): ChatInputLlmProfileState {
  const { conversationId } = useOptionalConversationId();
  const {
    data: conversation,
    isFetching: isConversationFetching,
    isError: isConversationError,
    fetchStatus: conversationFetchStatus,
  } = useActiveConversation();
  const { backend, orgId } = useActiveBackend();
  // A cloud `task-…` route has no real conversation id yet, so the
  // per-conversation /switch_profile would 404 and there is no runtime profile
  // store to read. Keep it on the launch/global profile list.
  const isTaskRoute = conversationId?.startsWith("task-") ?? false;
  const useConversationProfiles = Boolean(conversationId && !isTaskRoute);
  const globalProfilesQuery = useLlmProfiles();
  const activeConversationRuntime =
    useMemo<ConversationRuntimeContext | null>(() => {
      if (!conversationId || conversation?.id !== conversationId) return null;
      return {
        conversationUrl: conversation.conversation_url,
        sessionApiKey: conversation.session_api_key,
      };
    }, [
      conversation?.conversation_url,
      conversation?.id,
      conversation?.session_api_key,
      conversationId,
    ]);
  // The runtime URL changes with the session key; keep session API keys out of the cache key.
  // eslint-disable-next-line query/exhaustive-deps
  const conversationProfilesQuery = useQuery({
    queryKey: conversationId
      ? CONVERSATION_CONFIGURATION_QUERY_KEYS.llmProfiles(
          backend.id,
          backend.connectionRevision,
          conversationId,
          activeConversationRuntime?.conversationUrl ?? null,
        )
      : ["conversation-configuration-llm-profiles", backend.id, null],
    queryFn: () =>
      AgentServerConversationService.listConversationLlmProfiles(
        conversationId as string,
        activeConversationRuntime,
      ),
    enabled: useConversationProfiles,
    ...CONFIG_CACHE_OPTIONS,
    meta: { disableToast: true },
  });
  // The model-router status names the active manual route; keep session API keys out of the cache key.
  // eslint-disable-next-line query/exhaustive-deps
  const modelRouterQuery = useQuery({
    queryKey: conversationId
      ? CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouter(
          backend.id,
          backend.connectionRevision,
          conversationId,
          activeConversationRuntime?.conversationUrl ?? null,
        )
      : CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouter(
          backend.id,
          backend.connectionRevision,
          "",
          null,
        ),
    queryFn: () =>
      AgentServerConversationService.getModelRouter(
        conversationId as string,
        activeConversationRuntime,
      ),
    enabled: useConversationProfiles,
    ...CONFIG_CACHE_OPTIONS,
    meta: { disableToast: true },
  });
  const data =
    useConversationProfiles && conversationProfilesQuery.data
      ? conversationProfilesQuery.data
      : globalProfilesQuery.data;
  // A conversation's profiles can differ from the account's cached list. Until
  // the conversation-scoped list has loaded, that cache is only enough to show
  // something: it must not be used to drop a stamp or an optimistic pick.
  const conversationProfilesResolved =
    !useConversationProfiles || Boolean(conversationProfilesQuery.data);
  const modelRouterStatus = modelRouterQuery.data ?? null;
  const isLoading = useConversationProfiles
    ? (conversationProfilesQuery.isLoading || modelRouterQuery.isLoading) &&
      !globalProfilesQuery.data
    : globalProfilesQuery.isLoading;
  const queryClient = useQueryClient();
  const { data: agentProfiles } = useAgentProfiles({
    enabled: !conversationId || backend.kind === "cloud",
  });
  const agentProfilesAvailable = useAgentProfileAvailability();
  const canManageOrgProfiles = useCanManageOrgProfiles();
  const { switchAndLog } = useSwitchLlmProfileAndLog();
  // Read the switch's pending state globally by mutation key: the pill button
  // and the menu that fires the switch are separate hook instances, so a
  // per-observer `isPending` would never light up on the button (#1571).
  const isSwitching =
    useIsMutating({ mutationKey: SWITCH_LLM_PROFILE_MUTATION_KEY }) > 0;
  // Written by useSwitchLlmProfile's onSuccess -> recordModelSwitchMessage ->
  // recordSwitch on a successful switch, so the label/check update before the
  // conversation refetch lands the new llm_model.
  const rawOptimistic = useModelStore((s) =>
    conversationId ? s.activeProfileByConversation[conversationId] : undefined,
  );
  const homeLlmProfile = useModelStore((s) => s.homeLlmProfile);
  const setHomeLlmProfile = useModelStore((s) => s.setHomeLlmProfile);
  const setHomeReasoningSelection = useModelStore(
    (s) => s.setHomeReasoningSelection,
  );

  const conversationModel = conversation?.llm_model || null;
  // A pending, failed or paused conversation query can still carry the old
  // model; every site that reconciles against it waits for the same state.
  const conversationSettled =
    !isConversationFetching &&
    !isConversationError &&
    conversationFetchStatus !== "paused";
  // A pending or failed post-switch refetch can still carry the old model.
  const conversationModelConfirmed =
    conversationModel !== null && conversationSettled;
  const routerStatusSettled = modelRouterQuery.fetchStatus === "idle";
  const conversationProfilesSettled =
    conversationProfilesResolved &&
    conversationProfilesQuery.fetchStatus === "idle" &&
    !conversationProfilesQuery.isError;
  const canValidateConversationProfile =
    conversationProfilesSettled &&
    conversationModelConfirmed &&
    routerStatusSettled &&
    !modelRouterQuery.isError &&
    !isSwitching;
  const stampedProfile = conversation?.active_profile ?? null;
  const isRouterEnabled = Boolean(modelRouterStatus?.enabled);
  // A cloud conversation carries no stamped profile. The agent profile it
  // launched from names its LLM profile, which a model match cannot tell from
  // another profile on the same model. Local keeps its stamp: `default` there
  // launches with the active LLM profile, not its own.
  const launchedAgentProfileId =
    conversation?.launched_agent_profile?.agent_profile_id;
  const launchedAgentProfile =
    backend.kind === "cloud" && launchedAgentProfileId
      ? agentProfiles?.profiles?.find(
          (profile) => profile.id === launchedAgentProfileId,
        )
      : undefined;
  const launchedLlmProfile =
    launchedAgentProfile?.agent_kind === "openhands"
      ? launchedAgentProfile.llm_profile_ref
      : null;

  const allProfiles = data?.profiles ?? [];
  // Projects' judge runs a copy of a conversation's LLM, so a conversation
  // with no saved profile name would otherwise be named after the judge.
  const isJudgeLlmProfile = useIsJudgeLlmProfile();
  const namedByModel = useMemo(
    () =>
      (data?.profiles ?? []).filter((profile) => !isJudgeLlmProfile(profile)),
    [data?.profiles, isJudgeLlmProfile],
  );
  // An instance with Agent Profiles off launches without the activated
  // profile, so that profile neither names nor takes the home pick.
  const activeAgentProfile = agentProfilesAvailable
    ? agentProfiles?.profiles?.find(
        (profile) =>
          profile.id != null &&
          profile.id === agentProfiles.active_agent_profile_id,
      )
    : undefined;
  const profiles = useMemo(() => {
    if (!useConversationProfiles) {
      return filterProfilesForAgentAccess(allProfiles, activeAgentProfile);
    }
    if (isRouterEnabled) {
      const routedProfiles: ProfileInfo[] = [];
      const routedProfileNames = new Set<string>();
      for (const route of modelRouterStatus?.routes ?? []) {
        const profile = profileForRoute(allProfiles, route);
        if (!profile || routedProfileNames.has(profile.name)) continue;
        routedProfileNames.add(profile.name);
        routedProfiles.push(profile);
      }
      return routedProfiles;
    }

    const optimistic = rawOptimistic
      ? allProfiles.find((p) => p.name === rawOptimistic)
      : undefined;
    if (
      optimistic &&
      (isSameRunningModel(optimistic.model, conversationModel) ||
        (conversationProfilesSettled && !canValidateConversationProfile))
    ) {
      return [optimistic];
    }
    if (!canValidateConversationProfile) {
      // Until validation is possible, the optimistic pick can outlive a
      // profile-list snapshot. An unverified stored stamp is provisional too.
      const name =
        rawOptimistic ?? (conversationProfilesSettled ? null : stampedProfile);
      if (name) {
        const cached = allProfiles.find((p) => p.name === name);
        if (cached && isSameRunningModel(cached.model, conversationModel)) {
          return [cached];
        }
        const row = profileFromRoute({ name, model: conversationModel });
        if (row) return [row];
      }
    }
    if (conversationProfilesSettled && !canValidateConversationProfile) {
      const stamped = allProfiles.find((p) => p.name === stampedProfile);
      if (stamped) return [stamped];
    }
    const activeProfile = profileForActiveLlm(
      allProfiles,
      namedByModel,
      stampedProfile ?? launchedLlmProfile,
      conversationModel,
      data?.active_profile,
    );
    return activeProfile ? [activeProfile] : [];
  }, [
    allProfiles,
    canValidateConversationProfile,
    conversationModel,
    conversationProfilesSettled,
    namedByModel,
    data?.active_profile,
    isRouterEnabled,
    activeAgentProfile,
    launchedLlmProfile,
    modelRouterStatus,
    rawOptimistic,
    stampedProfile,
    useConversationProfiles,
  ]);
  const routerActiveProfile = useMemo(() => {
    if (!isRouterEnabled) return null;
    const routes = modelRouterStatus?.routes ?? [];
    const selectedRouteName =
      modelRouterStatus?.selection?.mode === "manual"
        ? (modelRouterStatus.selection.manual_route_name ?? null)
        : (modelRouterStatus?.last_route_name ?? null);
    if (!selectedRouteName) return null;

    const selectedRoute = routes.find(
      (route) => route.name === selectedRouteName,
    );
    if (profiles.some((profile) => profile.name === selectedRouteName)) {
      return selectedRouteName;
    }
    const selectedModel = selectedRoute?.model;
    return typeof selectedModel === "string"
      ? (profiles.find((profile) => profile.model === selectedModel)?.name ??
          null)
      : null;
  }, [isRouterEnabled, modelRouterStatus, profiles]);
  const routerSelectionConfirmed =
    modelRouterStatus !== null &&
    routerStatusSettled &&
    !modelRouterQuery.isError;
  // A held home pick names the profile the home launch (and its
  // start-task route) runs, until that profile is gone.
  const homePick =
    (!conversationId || isTaskRoute) &&
    homeLlmProfile &&
    profiles.some((p) => p.name === homeLlmProfile)
      ? homeLlmProfile
      : null;

  // An in-flight switch's optimistic entry wins during the pending switch window.
  // Outside that window, a stale optimistic entry that conflicts with confirmed
  // conversation data does not override the confirmed resolution.
  const optimisticProfileObj = rawOptimistic
    ? (allProfiles.find((p) => p.name === rawOptimistic) ??
      (isRouterEnabled
        ? profiles.find((p) => p.name === rawOptimistic)
        : undefined))
    : undefined;
  const isOptimisticConflicting =
    !isSwitching &&
    Boolean(
      (routerSelectionConfirmed &&
        conversationSettled &&
        conversationProfilesSettled &&
        routerActiveProfile &&
        rawOptimistic &&
        rawOptimistic !== routerActiveProfile) ||
      (canValidateConversationProfile &&
        !routerActiveProfile &&
        rawOptimistic &&
        !isSameRunningModel(optimisticProfileObj?.model, conversationModel)),
    );
  const optimisticActiveProfile = isOptimisticConflicting
    ? undefined
    : rawOptimistic;

  // Resolution priority (mirrors the former SwitchProfileButton):
  //   1. Optimistic (just-clicked) — during an in-flight switch, or if not
  //      conflicting with confirmed conversation data.
  //   2. Profile stamped on the conversation, validated against the live list
  //      AND confirmed to match the conversation's running llm_model. A stale
  //      browser stamp whose model disagrees with backend llm_model falls through
  //      to model matching.
  //   3. Profile whose model matches the running llm_model.
  //   4. Before the first message, a held home pick, else the
  //      active agent profile's own LLM, which the launch runs, else the
  //      user-level active_profile.
  const stampedProfileObj = stampedProfile
    ? (allProfiles.find((p) => p.name === stampedProfile) ??
      (isRouterEnabled
        ? profiles.find((p) => p.name === stampedProfile)
        : undefined))
    : undefined;
  const isStampConflicting = Boolean(
    canValidateConversationProfile &&
    stampedProfileObj &&
    routerActiveProfile !== stampedProfile &&
    !isSameRunningModel(stampedProfileObj.model, conversationModel),
  );
  const conversationProfile =
    (stampedProfileObj || (!conversationProfilesSettled && stampedProfile)) &&
    !isStampConflicting
      ? stampedProfile
      : null;

  // Reconcile only from settled conversation data. A stale model must not
  // clear a fresh pick or refresh its stamp, which would also prevent older
  // switch observations from restoring the correct stamp on reload.
  useEffect(() => {
    if (!conversationId) return;
    // A confirmed router selection identifies the active profile even when
    // the conversation has not reported a model yet.
    if (
      !isSwitching &&
      conversationSettled &&
      conversationProfilesSettled &&
      routerSelectionConfirmed &&
      routerActiveProfile
    ) {
      const opt =
        useModelStore.getState().activeProfileByConversation[conversationId];
      if (opt && opt !== routerActiveProfile) {
        useModelStore.getState().clearActiveProfile(conversationId);
      }
    }
    if (!canValidateConversationProfile) return;
    // History and switch callbacks can write a new stamp without changing the
    // cached conversation's active_profile. Only repair the stamp we checked.
    if (
      isStampConflicting &&
      !routerActiveProfile &&
      getStoredConversationMetadata(conversationId)?.active_profile ===
        stampedProfile
    ) {
      // The derived row can be a display-only placeholder when routing is
      // off. Keep real rows in precedence order without stamping a placeholder.
      const repairProfiles = profiles.filter(
        (profile) =>
          (isRouterEnabled || allProfiles.includes(profile)) &&
          !isJudgeLlmProfile(profile),
      );
      const repaired =
        findProfileForRunningModel(
          repairProfiles,
          conversationModel,
          namedByModel,
        )?.name ?? null;
      mergeStoredConversationMetadata(conversationId, {
        active_profile: repaired,
        stamped_at: new Date().toISOString(),
      });
    }
    const opt =
      useModelStore.getState().activeProfileByConversation[conversationId];
    if (opt && opt !== routerActiveProfile) {
      const optProfile =
        allProfiles.find((p) => p.name === opt) ??
        (isRouterEnabled ? profiles.find((p) => p.name === opt) : undefined);
      if (
        routerActiveProfile ||
        !isSameRunningModel(optProfile?.model, conversationModel)
      ) {
        useModelStore.getState().clearActiveProfile(conversationId);
      }
    }
  }, [
    conversationId,
    canValidateConversationProfile,
    conversationModel,
    conversationProfilesSettled,
    conversationSettled,
    isRouterEnabled,
    isStampConflicting,
    isSwitching,
    routerSelectionConfirmed,
    routerActiveProfile,
    stampedProfile,
    profiles,
    allProfiles,
    namedByModel,
    isJudgeLlmProfile,
  ]);

  const agentLlmProfile =
    activeAgentProfile?.agent_kind === "openhands" &&
    profiles.some((p) => p.name === activeAgentProfile.llm_profile_ref)
      ? activeAgentProfile.llm_profile_ref
      : null;
  // A local `default` runs the active LLM profile, so a home pick activates
  // it; any other profile keeps the pick as its own LLM.
  const ownsHomeLlm =
    !conversationId &&
    agentLlmProfile !== null &&
    !(
      backend.kind === "local" &&
      activeAgentProfile?.name === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME
    );
  const currentProfileName =
    optimisticActiveProfile ??
    routerActiveProfile ??
    conversationProfile ??
    (!isRouterEnabled &&
    !stampedProfile &&
    launchedLlmProfile &&
    profiles.some(
      (profile) =>
        profile.name === launchedLlmProfile &&
        (!conversationModel ||
          isSameRunningModel(profile.model, conversationModel)),
    )
      ? launchedLlmProfile
      : null) ??
    (conversationModel
      ? (findProfileForRunningModel(
          profiles.filter((profile) => !isJudgeLlmProfile(profile)),
          conversationModel,
          namedByModel,
        )?.name ??
        // If the judge is the only match, the model is all we know.
        (profiles.some((p) => p.model === conversationModel)
          ? conversationModel
          : null))
      : (homePick ?? agentLlmProfile ?? data?.active_profile ?? null));
  const currentProfileModel =
    profiles.find((p) => p.name === currentProfileName)?.model ??
    conversationModel ??
    null;

  // On a start-task route the pill still names the active profile; only the
  // selectable rows drop out.
  const canSwitchProfile = !isTaskRoute;

  const selectProfile = useCallback(
    (profileName: string) => {
      if (!canSwitchProfile) return;
      const selectedProfile = profiles.find((p) => p.name === profileName);
      // A confirmed router selection names the running profile even before the
      // conversation reports a model. With routing off and no confirmed model,
      // the optimistic pick or the stamp is what the pill itself names, so
      // re-selecting that row is a no-op whether the profile list has settled
      // or not.
      const isAlreadyRunningInConversation =
        conversationId &&
        profileName === currentProfileName &&
        ((conversationModel &&
          (isSameRunningModel(selectedProfile?.model, conversationModel) ||
            (!canValidateConversationProfile &&
              !isRouterEnabled &&
              selectedProfile))) ||
          (!canValidateConversationProfile &&
            !isRouterEnabled &&
            (rawOptimistic === profileName || stampedProfile === profileName) &&
            selectedProfile) ||
          (routerSelectionConfirmed && routerActiveProfile === profileName));
      if (
        profileName === currentProfileName &&
        (isAlreadyRunningInConversation || !conversationId)
      ) {
        return;
      }
      if (!conversationId) {
        // Switching LLM profile on Home clears any launch-only reasoning effort
        // override chosen for the previous profile so it cannot carry over.
        setHomeReasoningSelection(null);
        // A home-page LLM profile pick is an explicit model choice made before
        // the first message: mark it for this (backend, org) so the next home
        // launch from `HomeChatLauncher` passes `suppressRouterAtStart: true`
        // for that single conversation without affecting non-home launches or
        // other backends/orgs.
        markHomeModelPick(backend.id, orgId);
        // A home pick edits the org's agent profile or activates the LLM
        // profile org-wide, both of which a cloud member can only 403 on.
        // Hold a member's pick for the next home launch (sent as
        // `llm_profile`). On cloud, hold any pick that would activate too:
        // activating moves the default LLM profile of every org member.
        if (
          !canManageOrgProfiles ||
          (backend.kind === "cloud" && !(ownsHomeLlm && activeAgentProfile))
        ) {
          setHomeLlmProfile(profileName);
          return;
        }
        setHomeLlmProfile(null);
        if (ownsHomeLlm && activeAgentProfile) {
          updateAgentProfile(
            queryClient,
            activeAgentProfile.name,
            llmProfileMirrored(profileName),
          );
          return;
        }
      }
      if (activeConversationRuntime) {
        switchAndLog(conversationId, profileName, activeConversationRuntime);
      } else {
        switchAndLog(conversationId, profileName);
      }
    },
    [
      backend.id,
      backend.kind,
      orgId,
      canManageOrgProfiles,
      canSwitchProfile,
      canValidateConversationProfile,
      conversationId,
      conversationModel,
      stampedProfile,
      currentProfileName,
      isRouterEnabled,
      profiles,
      routerActiveProfile,
      routerSelectionConfirmed,
      rawOptimistic,
      setHomeLlmProfile,
      setHomeReasoningSelection,
      switchAndLog,
      ownsHomeLlm,
      activeAgentProfile,
      activeConversationRuntime,
      queryClient,
    ],
  );

  return {
    profiles,
    currentProfileName,
    currentProfileModel,
    isLoading,
    isSwitching,
    canSwitchProfile,
    selectProfile,
  };
}
