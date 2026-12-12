import { useCallback, useEffect, useMemo } from "react";
import { useIsMutating, useQuery, useQueryClient } from "@tanstack/react-query";
import { WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME } from "#/api/agent-profiles-service/agent-profiles-service.api";
import { mergeStoredConversationMetadata } from "#/api/conversation-metadata-store";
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
import { useIsHomeComposer } from "#/context/home-composer-context";
import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";
import { SWITCH_LLM_PROFILE_MUTATION_KEY } from "#/hooks/mutation/use-switch-llm-profile";
import { homePickScopeKey, useModelStore } from "#/stores/model-store";

// Tracks the `(backendId, orgId)` for which a home-page LLM profile pick is
// pending before the first message. Read and cleared only by `HomeChatLauncher`
// (so non-home `useCreateConversation` callers neither consume nor are affected
// by it), and keyed by backend + org so a pick on one environment never carries
// over to another.
let pendingHomePickKey: string | null = null;

export function markHomeModelPick(
  backendId: string,
  orgId?: string | null,
): void {
  pendingHomePickKey = homePickScopeKey(backendId, orgId);
}

export function hasPendingHomeModelPick(
  backendId: string,
  orgId?: string | null,
): boolean {
  return pendingHomePickKey === homePickScopeKey(backendId, orgId);
}

export function clearPendingHomeModelPick(
  backendId?: string,
  orgId?: string | null,
): void {
  if (
    backendId === undefined ||
    pendingHomePickKey === homePickScopeKey(backendId, orgId)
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
  if (activeProfile && (!model || activeProfile.model === model)) {
    return activeProfile;
  }
  if (model) {
    return (
      namedByModel.find((profile) => profile.model === model) ?? {
        name: activeProfileName || model,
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
  if (activeAgentProfile.available_llm_profile_refs === "all") {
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
   * True on the Home composer, where picking a profile applies only to the
   * next chat and leaves saved defaults untouched (#20323).
   */
  isSingleChatPick: boolean;
  /**
   * Switch the LLM profile: live via `/switch_profile` inside a conversation.
   * On the home page the pick runs the next chat only and leaves the saved
   * Agent Profile and the org-wide active LLM profile untouched (#20323). Any
   * other pre-conversation composer keeps editing the saved profile.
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
  const { data: conversation, isFetching: isConversationFetching } =
    useActiveConversation();
  const { backend, orgId } = useActiveBackend();
  const isHomeComposer = useIsHomeComposer();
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
  // eslint-disable-next-line @tanstack/query/exhaustive-deps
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
  // eslint-disable-next-line @tanstack/query/exhaustive-deps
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
  const homeLlmPick = useModelStore((s) => s.homeLlmPick);
  const setHomeLlmPick = useModelStore((s) => s.setHomeLlmPick);
  const homePickScope = homePickScopeKey(backend.id, orgId);
  const homeLlmProfile =
    homeLlmPick?.scopeKey === homePickScope ? homeLlmPick.profileName : null;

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
    if (modelRouterStatus?.enabled) {
      const routedProfiles: ProfileInfo[] = [];
      const routedProfileNames = new Set<string>();
      for (const route of modelRouterStatus.routes ?? []) {
        const profile = profileForRoute(allProfiles, route);
        if (!profile || routedProfileNames.has(profile.name)) continue;
        routedProfileNames.add(profile.name);
        routedProfiles.push(profile);
      }
      return routedProfiles;
    }

    const activeProfile = profileForActiveLlm(
      allProfiles,
      namedByModel,
      conversation?.active_profile ?? launchedLlmProfile,
      conversation?.llm_model,
      data?.active_profile,
    );
    return activeProfile ? [activeProfile] : [];
  }, [
    allProfiles,
    namedByModel,
    activeAgentProfile,
    conversation?.active_profile,
    conversation?.llm_model,
    data?.active_profile,
    launchedLlmProfile,
    modelRouterStatus,
    useConversationProfiles,
  ]);
  const routerActiveProfile = useMemo(() => {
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
  }, [modelRouterStatus, profiles]);
  const routerSelectionConfirmed =
    modelRouterStatus !== null && !modelRouterQuery.isFetching;
  const conversationModel = conversation?.llm_model ?? null;
  // The conversation query serves stale cached `llm_model` during the
  // background refetch a successful switch triggers (invalidateQueries in
  // onSuccess). Until that refetch lands, `conversationModel` still reflects
  // the pre-switch model, so treating it as authoritative would (a) drop the
  // just-written optimistic entry on render and (b) make the repair effect
  // rewrite the just-persisted stamp back to the pre-switch profile with a
  // fresh stamped_at — which can then suppress seedModelSwitchesFromHistory's
  // corrective re-stamp on reload. Only treat the model as confirmed when the
  // fetch is not in flight.
  const conversationModelConfirmed =
    conversationModel !== null && !isConversationFetching;
  // A home pick names the profile the next home launch (and its start-task
  // route) runs, until that profile is gone. Non-home pre-conversation
  // composers (automation setup) keep their own saved selection instead of
  // displaying Home's pending pick.
  const homePick =
    ((!conversationId && isHomeComposer) || isTaskRoute) &&
    homeLlmProfile &&
    profiles.some((p) => p.name === homeLlmProfile)
      ? homeLlmProfile
      : null;

  // An in-flight switch's optimistic entry wins during the pending switch window.
  // Outside that window, a stale optimistic entry that conflicts with confirmed
  // conversation data does not override the confirmed resolution.
  const optimisticProfileObj = rawOptimistic
    ? (profiles.find((p) => p.name === rawOptimistic) ??
      allProfiles.find((p) => p.name === rawOptimistic))
    : undefined;
  const isOptimisticConflicting =
    !isSwitching &&
    Boolean(
      (routerSelectionConfirmed &&
        routerActiveProfile &&
        rawOptimistic &&
        rawOptimistic !== routerActiveProfile) ||
      (conversationModelConfirmed &&
        !routerActiveProfile &&
        optimisticProfileObj &&
        optimisticProfileObj.model !== conversationModel),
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
  //   4. Before the first message, a pending home pick, else the
  //      active agent profile's own LLM, which the launch runs, else the
  //      user-level active_profile.
  const stampedProfile = conversation?.active_profile ?? null;
  const stampedProfileObj = stampedProfile
    ? (profiles.find((p) => p.name === stampedProfile) ??
      allProfiles.find((p) => p.name === stampedProfile))
    : undefined;
  const isStampConflicting = Boolean(
    stampedProfileObj &&
    conversationModelConfirmed &&
    stampedProfileObj.model !== conversationModel,
  );
  const conversationProfile =
    stampedProfileObj && !isStampConflicting ? stampedProfile : null;

  // When a confirmed fetch disagrees with browser metadata, repair or clear the
  // stored stamp without dropping other metadata fields. Skip while the
  // conversation query is refetching (e.g. after a switch's invalidateQueries):
  // the cached llm_model is stale there, so running the repair would rewrite a
  // just-persisted stamp back to the pre-switch profile and clear the fresh
  // optimistic entry. The effect re-runs when the refetch lands.
  useEffect(() => {
    if (!conversationId || !conversationModelConfirmed) return;
    if (stampedProfile) {
      const stamped =
        profiles.find((p) => p.name === stampedProfile) ??
        allProfiles.find((p) => p.name === stampedProfile);
      if (stamped && stamped.model !== conversationModel) {
        const repaired =
          profiles.find(
            (p) => p.model === conversationModel && !isJudgeLlmProfile(p),
          )?.name ??
          namedByModel.find((p) => p.model === conversationModel)?.name ??
          null;
        mergeStoredConversationMetadata(conversationId, {
          active_profile: repaired,
          stamped_at: new Date().toISOString(),
        });
      }
    }
    if (!isSwitching) {
      const opt =
        useModelStore.getState().activeProfileByConversation[conversationId];
      if (opt) {
        const optProfile =
          profiles.find((p) => p.name === opt) ??
          allProfiles.find((p) => p.name === opt);
        if (optProfile && optProfile.model !== conversationModel) {
          useModelStore.getState().clearActiveProfile(conversationId);
        }
      }
    }
  }, [
    conversationId,
    conversationModelConfirmed,
    conversationModel,
    stampedProfile,
    profiles,
    allProfiles,
    namedByModel,
    isJudgeLlmProfile,
    isSwitching,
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
  // What a home launch runs when nothing is picked: a profile that owns its
  // LLM runs that ref, anything else (a local `default`, a stale ref) runs the
  // active LLM profile — the same resolution `resolveConversationLaunch` makes.
  const implicitHomeLlmProfile = ownsHomeLlm
    ? agentLlmProfile
    : (data?.active_profile ?? null);
  const currentProfileName =
    optimisticActiveProfile ??
    routerActiveProfile ??
    conversationProfile ??
    (conversationModel
      ? (profiles.find(
          (p) => p.model === conversationModel && !isJudgeLlmProfile(p),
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
  const isSingleChatPick = !conversationId && isHomeComposer;

  const selectProfile = useCallback(
    (profileName: string) => {
      if (!canSwitchProfile) return;
      const selectedProfile = profiles.find((p) => p.name === profileName);
      const isAlreadyRunningInConversation =
        conversationId &&
        conversationModel &&
        selectedProfile?.model === conversationModel &&
        profileName === currentProfileName;
      if (
        profileName === currentProfileName &&
        (isAlreadyRunningInConversation || !conversationId)
      ) {
        return;
      }
      if (isSingleChatPick) {
        // A home pick runs one chat and nothing else: it must never rewrite
        // the saved Agent Profile or activate an LLM profile org-wide
        // (#20323). Marking it for this (backend, org) also makes the next
        // home launch suppress route-at-start for that single conversation,
        // without affecting non-home launches or other backends/orgs.
        if (profileName === implicitHomeLlmProfile) {
          // Back on the model the Agent Profile already saves: nothing to
          // override, so drop any pick still pending for this environment.
          setHomeLlmPick(null);
          clearPendingHomeModelPick(backend.id, orgId);
          return;
        }
        markHomeModelPick(backend.id, orgId);
        setHomeLlmPick({ profileName, scopeKey: homePickScope });
        return;
      }
      if (!conversationId) {
        // A pre-conversation composer that cannot launch a Home chat (the
        // automation setup form) has no launch to carry a pick, so it keeps
        // editing the saved profile — but never queues anything for a later
        // Home chat.
        if (!canManageOrgProfiles) return;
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
      orgId,
      canManageOrgProfiles,
      canSwitchProfile,
      conversationId,
      conversationModel,
      currentProfileName,
      homePickScope,
      implicitHomeLlmProfile,
      isSingleChatPick,
      profiles,
      setHomeLlmPick,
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
    isSingleChatPick,
    selectProfile,
  };
}
