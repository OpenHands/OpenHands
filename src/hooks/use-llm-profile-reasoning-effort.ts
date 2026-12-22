import type { LlmReasoningEffort } from "#/api/conversation-service/agent-server-conversation-service.types";
import { useCallback, useMemo } from "react";
import { useIsMutating, useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import type { ACPEffortChoice } from "#/constants/acp-providers";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import {
  CONFIG_CACHE_OPTIONS,
  CONVERSATION_CONFIGURATION_QUERY_KEYS,
  LLM_PROFILES_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import {
  SWITCH_REASONING_EFFORT_MUTATION_KEY,
  useSwitchReasoningEffort,
} from "#/hooks/mutation/use-switch-reasoning-effort";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useModelStore } from "#/stores/model-store";
import { I18nKey } from "#/i18n/declaration";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

export const LLM_REASONING_EFFORT_OPTIONS: readonly LlmReasoningEffort[] = [
  "none",
  "low",
  "medium",
  "high",
  "xhigh",
];

const REASONING_EFFORT_I18N_KEYS: Record<LlmReasoningEffort, I18nKey> = {
  none: I18nKey.SCHEMA$LLM$REASONING_EFFORT$CHOICE$NONE,
  low: I18nKey.SCHEMA$LLM$REASONING_EFFORT$CHOICE$LOW,
  medium: I18nKey.SCHEMA$LLM$REASONING_EFFORT$CHOICE$MEDIUM,
  high: I18nKey.SCHEMA$LLM$REASONING_EFFORT$CHOICE$HIGH,
  xhigh: I18nKey.SCHEMA$LLM$REASONING_EFFORT$CHOICE$XHIGH,
};

export function isLlmReasoningEffort(
  value: unknown,
): value is LlmReasoningEffort {
  return (
    value === "none" ||
    value === "low" ||
    value === "medium" ||
    value === "high" ||
    value === "xhigh"
  );
}

export function normalizeReasoningEffort(
  value: unknown,
): LlmReasoningEffort | null {
  if (typeof value !== "string") return null;
  const normalized = value.trim().toLowerCase();
  return isLlmReasoningEffort(normalized) ? normalized : null;
}

/**
 * Ordered accepted effort values declared by the SDK capability layer in a
 * profile's `capability_overrides.reasoning_effort_levels` (#7718 / #7720).
 * Returns null when the profile declares no value set.
 */
export function getDeclaredReasoningEffortLevels(
  config: Record<string, unknown> | null | undefined,
): string[] | null {
  if (!config) return null;
  const overrides = config.capability_overrides;
  if (
    typeof overrides !== "object" ||
    overrides === null ||
    Array.isArray(overrides)
  ) {
    return null;
  }
  const levels = (overrides as Record<string, unknown>).reasoning_effort_levels;
  if (!Array.isArray(levels)) return null;

  const seen = new Set<string>();
  const normalized: string[] = [];
  for (const level of levels) {
    if (typeof level !== "string") continue;
    const value = level.trim().toLowerCase();
    if (!value || seen.has(value)) continue;
    seen.add(value);
    normalized.push(value);
  }
  return normalized.length > 0 ? normalized : null;
}

export function getReasoningEffortLabel(
  effort: string | null | undefined,
  choices: readonly ACPEffortChoice[],
  t: (key: I18nKey) => string,
): string | null {
  if (!effort) return null;
  const known = normalizeReasoningEffort(effort);
  if (known) return t(REASONING_EFFORT_I18N_KEYS[known]);
  return choices.find((choice) => choice.value === effort)?.label ?? effort;
}

export interface UseLlmProfileReasoningEffortOptions {
  profileName: string | null;
  canSwitchProfile: boolean;
  enabled: boolean;
}

export interface LlmProfileReasoningEffortState {
  /** Supported effort choices for the current surface; empty hides the control. */
  effortChoices: ACPEffortChoice[];
  /** Optional `null` choice that clears the conversation/launch override to default. */
  defaultOption: { value: null; label: string } | null;
  /** Currently active effort (`null` means model/agent default). */
  reasoningEffort: string | null;
  /** Localized label for `reasoningEffort`, or `null` when unset. */
  reasoningEffortLabel: string | null;
  canEditEffort: boolean;
  isUpdating: boolean;
  setReasoningEffort: (next: string | null) => Promise<void>;
}

/**
 * Manages native OpenHands reasoning effort across Home and active
 * conversations in step with `software-agent-sdk#7446`:
 *
 * - **Home (pre-start)**: Reads the saved LLM profile's default effort and
 *   stores any user change as a launch-only override (`homeReasoningSelection`,
 *   forwarded as `agent_launch_additions.selected_reasoning_effort`). Never
 *   mutates the saved LLM profile.
 * - **Active conversation**: Reads the server-reported `llm_available_efforts`
 *   and `llm_current_effort` (plus Cloud runtime state when needed), hides the
 *   control when the model/server reports none, and switches effort
 *   conversation-scoped via the SDK without changing the saved profile.
 */
export function useLlmProfileReasoningEffort({
  profileName,
  canSwitchProfile,
  enabled,
}: UseLlmProfileReasoningEffortOptions): LlmProfileReasoningEffortState {
  const { t } = useTranslation("openhands");
  const { backend, orgId } = useActiveBackend();
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const switchReasoningEffort = useSwitchReasoningEffort();
  const isSwitchPending =
    useIsMutating({ mutationKey: SWITCH_REASONING_EFFORT_MUTATION_KEY }) > 0;
  const homeReasoningSelection = useModelStore((s) => s.homeReasoningSelection);
  const setHomeReasoningSelection = useModelStore(
    (s) => s.setHomeReasoningSelection,
  );

  const isTaskRoute = conversationId?.startsWith("task-") ?? false;
  const isHome = !conversationId;
  const isInConversation = Boolean(conversationId && !isTaskRoute);

  const profileDetailQueryKey = useMemo(
    () => LLM_PROFILES_QUERY_KEYS.detail(backend.id, orgId, profileName ?? ""),
    [backend.id, orgId, profileName],
  );

  // On Home, read the saved profile's configured reasoning_effort as the
  // baseline before the user picks a launch-only override.
  const detailQuery = useQuery({
    queryKey: profileDetailQueryKey,
    queryFn: () => ProfilesService.getProfile(profileName as string),
    enabled: Boolean(enabled && isHome && profileName),
    retry: false,
    ...CONFIG_CACHE_OPTIONS,
    meta: { disableToast: true },
  });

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

  // The Cloud app API may omit effort fields or lag behind the live runtime.
  const shouldFetchCloudRuntimeEffort = Boolean(
    enabled &&
    isInConversation &&
    backend.kind === "cloud" &&
    conversation?.id === conversationId &&
    conversation.agent_kind !== "acp" &&
    conversation.conversation_url &&
    conversation.session_api_key &&
    conversation.sandbox_status === "RUNNING",
  );
  // Keep session API keys out of the query key.
  // eslint-disable-next-line query/exhaustive-deps
  const cloudRuntimeQuery = useQuery({
    queryKey: CONVERSATION_CONFIGURATION_QUERY_KEYS.llmSessionRuntime(
      conversationId ?? "",
      conversation?.conversation_url ?? null,
    ),
    queryFn: () =>
      AgentServerConversationService.getRuntimeConversation(
        conversationId as string,
        conversation?.conversation_url,
        conversation?.session_api_key,
      ),
    enabled: shouldFetchCloudRuntimeEffort,
    retry: false,
    ...CONFIG_CACHE_OPTIONS,
    meta: { disableToast: true },
  });

  const profileConfig =
    (detailQuery.data?.config as Record<string, unknown> | undefined) ?? null;
  const profileSavedEffort = normalizeReasoningEffort(
    profileConfig?.reasoning_effort,
  );
  const declaredEffortLevels = getDeclaredReasoningEffortLevels(profileConfig);

  const runtimeEffort = shouldFetchCloudRuntimeEffort
    ? cloudRuntimeQuery.data
    : undefined;
  const activeChoices = runtimeEffort
    ? runtimeEffort.available_efforts
    : conversation?.llm_available_efforts;
  const activeEffort = runtimeEffort
    ? runtimeEffort.current_effort
    : conversation?.llm_current_effort;

  const effortChoices = useMemo<ACPEffortChoice[]>(() => {
    if (!enabled || isTaskRoute) return [];
    if (isHome) {
      if (!profileName) return [];
      // Prefer the profile's declared accepted values (SDK capability layer).
      // The Home picker sends `selected_reasoning_effort`, whose published
      // launch contract still accepts the five core levels; declared values
      // outside that set remain usable in active conversations, where the
      // server reports the full available effort list.
      const levels = declaredEffortLevels
        ? declaredEffortLevels.filter(isLlmReasoningEffort)
        : LLM_REASONING_EFFORT_OPTIONS;
      return levels.map((level) => ({
        value: level,
        label: getReasoningEffortLabel(level, [], t) ?? level,
      }));
    }
    if (conversation?.agent_kind === "acp") return [];
    const rawChoices = activeChoices ?? [];
    return rawChoices.map((choice) => ({
      value: choice.value,
      label:
        getReasoningEffortLabel(choice.value, rawChoices, t) ?? choice.label,
    }));
  }, [
    activeChoices,
    conversation?.agent_kind,
    declaredEffortLevels,
    enabled,
    isHome,
    isTaskRoute,
    profileName,
    t,
  ]);

  const reasoningEffort = useMemo<string | null>(() => {
    if (!enabled || isTaskRoute || effortChoices.length === 0) return null;
    if (isHome) {
      if (
        profileName &&
        homeReasoningSelection?.profileName === profileName &&
        effortChoices.some(
          (choice) => choice.value === homeReasoningSelection.effort,
        )
      ) {
        return homeReasoningSelection.effort;
      }
      const savedIsOffered =
        profileSavedEffort !== null &&
        effortChoices.some((choice) => choice.value === profileSavedEffort);
      return savedIsOffered ? profileSavedEffort : null;
    }
    return activeEffort ?? null;
  }, [
    activeEffort,
    effortChoices,
    enabled,
    homeReasoningSelection,
    isHome,
    isTaskRoute,
    profileName,
    profileSavedEffort,
  ]);

  // In an active conversation, `switch_reasoning_effort(null)` clears the
  // per-conversation effort back to the model's built-in default. On Home,
  // `selected_reasoning_effort` can only override (or omit to use the saved
  // profile's own setting), so offer Default only when the saved profile itself
  // has no explicit reasoning effort.
  const defaultOption = useMemo<{ value: null; label: string } | null>(() => {
    if (effortChoices.length === 0) return null;
    const savedIsOffered =
      profileSavedEffort !== null &&
      effortChoices.some((choice) => choice.value === profileSavedEffort);
    if (isInConversation || (isHome && !savedIsOffered)) {
      return {
        value: null,
        label: t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT),
      };
    }
    return null;
  }, [effortChoices, isHome, isInConversation, profileSavedEffort, t]);

  const reasoningEffortLabel = useMemo(
    () => getReasoningEffortLabel(reasoningEffort, effortChoices, t),
    [effortChoices, reasoningEffort, t],
  );

  const canEditEffort = Boolean(
    enabled &&
    !isTaskRoute &&
    canSwitchProfile &&
    effortChoices.length > 0 &&
    (isInConversation || Boolean(profileName)),
  );

  const isUpdating = isInConversation && isSwitchPending;

  const setReasoningEffort = useCallback(
    async (next: string | null) => {
      if (!canEditEffort || isUpdating || next === reasoningEffort) {
        return;
      }
      if (isHome) {
        if (!profileName) return;
        const effort = normalizeReasoningEffort(next);
        if (effort === null || effort === profileSavedEffort) {
          setHomeReasoningSelection(null);
        } else if (isLlmReasoningEffort(effort)) {
          setHomeReasoningSelection({ profileName, effort });
        }
        return;
      }
      if (!conversationId) return;
      try {
        await switchReasoningEffort.mutateAsync({
          conversationId,
          effort: next,
          runtime: activeConversationRuntime,
        });
      } catch (error) {
        console.error("Failed to update reasoning effort:", error);
        displayErrorToast(t(I18nKey.ERROR$GENERIC));
      }
    },
    [
      activeConversationRuntime,
      canEditEffort,
      conversationId,
      isHome,
      isUpdating,
      profileName,
      profileSavedEffort,
      reasoningEffort,
      setHomeReasoningSelection,
      switchReasoningEffort,
      t,
    ],
  );

  return {
    effortChoices,
    defaultOption,
    reasoningEffort,
    reasoningEffortLabel,
    canEditEffort,
    isUpdating,
    setReasoningEffort,
  };
}
