import { useCallback, useEffect, useMemo } from "react";
import { useIsMutating, useQuery } from "@tanstack/react-query";
import { mergeStoredConversationMetadata } from "#/api/conversation-metadata-store";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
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
import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";
import { SWITCH_LLM_PROFILE_MUTATION_KEY } from "#/hooks/mutation/use-switch-llm-profile";
import { useModelStore } from "#/stores/model-store";
import { isHomePickFor, markHomeModelPick } from "#/stores/home-model-pick";
import { useOwnsHomeModelPick } from "#/context/home-model-pick-owner-context";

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
      allProfiles.find((profile) => profile.model === model) ?? {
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
   * start-task route and in a composer with no conversation that is not the
   * Home launcher (the new-automation form); the surfaces still name the
   * active profile, they just drop the selectable rows.
   */
  canSwitchProfile: boolean;
  /**
   * Switch the LLM profile: live via `/switch_profile` inside a conversation.
   * In the Home launcher it is held for the next successful home launch only
   * (the active agent profile with this LLM); it never saves or activates an
   * Agent Profile, personal default or organization default.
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
  const ownsHomeModelPick = useOwnsHomeModelPick();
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
  const { data: agentProfiles } = useAgentProfiles({
    enabled: !conversationId,
  });
  const agentProfilesAvailable = useAgentProfileAvailability();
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
  const homeModelPick = useModelStore((s) => s.homeModelPick);

  const allProfiles = data?.profiles ?? [];
  const profiles = useMemo(() => {
    if (!useConversationProfiles) {
      return allProfiles;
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
      conversation?.active_profile,
      conversation?.llm_model,
      data?.active_profile,
    );
    return activeProfile ? [activeProfile] : [];
  }, [
    allProfiles,
    conversation?.active_profile,
    conversation?.llm_model,
    data?.active_profile,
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
  // In the Home launcher, the pick for this backend/org names the profile the
  // next home launch runs, until that profile is gone. A start-task route shows
  // what its own launch recorded instead (see launchConversation), and other
  // composers never show it.
  const homePick =
    !conversationId &&
    ownsHomeModelPick &&
    isHomePickFor(homeModelPick, backend.id, orgId) &&
    profiles.some((p) => p.name === homeModelPick.profileName)
      ? homeModelPick.profileName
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
  //   4. Before the first message, the Home pick, else the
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
          profiles.find((p) => p.model === conversationModel)?.name ??
          allProfiles.find((p) => p.model === conversationModel)?.name ??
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
    isSwitching,
  ]);

  // An instance with Agent Profiles off launches without the activated
  // profile, so that profile does not name the home LLM.
  const activeAgentProfile = agentProfilesAvailable
    ? agentProfiles?.profiles?.find(
        (profile) =>
          profile.id != null &&
          profile.id === agentProfiles.active_agent_profile_id,
      )
    : undefined;
  const agentLlmProfile =
    activeAgentProfile?.agent_kind === "openhands" &&
    profiles.some((p) => p.name === activeAgentProfile.llm_profile_ref)
      ? activeAgentProfile.llm_profile_ref
      : null;
  const currentProfileName =
    optimisticActiveProfile ??
    routerActiveProfile ??
    conversationProfile ??
    (conversationModel
      ? (profiles.find((p) => p.model === conversationModel)?.name ?? null)
      : (homePick ?? agentLlmProfile ?? data?.active_profile ?? null));
  const currentProfileModel =
    profiles.find((p) => p.name === currentProfileName)?.model ??
    conversationModel ??
    null;

  // On a start-task route the pill still names the active profile; only the
  // selectable rows drop out. Before a conversation exists only the Home
  // launcher can take a pick; another composer has nothing to apply it to.
  const canSwitchProfile =
    !isTaskRoute && (Boolean(conversationId) || ownsHomeModelPick);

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
      if (!conversationId) {
        // A home pick is an explicit model choice for the next conversation
        // only, for every role: hold it for this (backend, org) and let
        // `HomeChatLauncher` run the active agent profile with it once (and
        // skip route-at-start for that launch). Saving a default stays an
        // explicit Settings action, so nothing is written or activated here.
        markHomeModelPick(backend.id, orgId, profileName);
        return;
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
      canSwitchProfile,
      conversationId,
      conversationModel,
      currentProfileName,
      profiles,
      switchAndLog,
      activeConversationRuntime,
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
