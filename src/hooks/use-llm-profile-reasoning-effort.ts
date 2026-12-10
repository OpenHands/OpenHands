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

export type LlmReasoningEffort = "none" | "low" | "medium" | "high" | "xhigh";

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

export function getReasoningEffortI18nKey(effort: LlmReasoningEffort): I18nKey {
  return REASONING_EFFORT_I18N_KEYS[effort];
}

export function normalizeReasoningEffort(
  value: unknown,
): LlmReasoningEffort | null {
  if (typeof value !== "string") return null;
  const normalized = value.trim().toLowerCase();
  if (
    normalized === "none" ||
    normalized === "low" ||
    normalized === "medium" ||
    normalized === "high" ||
    normalized === "xhigh"
  ) {
    return normalized;
  }
  return null;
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
 *   conversation-scoped via `POST /switch_reasoning_effort` (falling back to
 *   conversation-scoped `switchLLM` on older clients/servers).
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

  // On Cloud, the App API may not mirror native effort fields yet; read them
  // from the conversation's running runtime sandbox directly.
  const shouldFetchCloudRuntimeEffort = Boolean(
    enabled &&
    isInConversation &&
    backend.kind === "cloud" &&
    conversation?.id === conversationId &&
    conversation.agent_kind !== "acp" &&
    !conversation.llm_available_efforts?.length &&
    conversation.conversation_url &&
    conversation.session_api_key &&
    conversation.sandbox_status === "RUNNING",
  );
  // Keep session API keys out of the query key.
  // eslint-disable-next-line @tanstack/query/exhaustive-deps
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

  const profileSavedEffort = normalizeReasoningEffort(
    (detailQuery.data?.config as Record<string, unknown> | undefined)
      ?.reasoning_effort,
  );

  const effortChoices = useMemo<ACPEffortChoice[]>(() => {
    if (!enabled || isTaskRoute) return [];
    if (isHome) {
      if (!profileName) return [];
      return LLM_REASONING_EFFORT_OPTIONS.map((level) => ({
        value: level,
        label: t(REASONING_EFFORT_I18N_KEYS[level]),
      }));
    }
    if (conversation?.agent_kind === "acp") return [];
    const rawChoices =
      conversation?.llm_available_efforts &&
      conversation.llm_available_efforts.length > 0
        ? conversation.llm_available_efforts
        : backend.kind === "cloud"
          ? (cloudRuntimeQuery.data?.available_efforts ?? [])
          : [];
    return rawChoices.map((choice) => ({
      value: choice.value,
      label:
        getReasoningEffortLabel(choice.value, rawChoices, t) ?? choice.label,
    }));
  }, [
    backend.kind,
    cloudRuntimeQuery.data?.available_efforts,
    conversation?.agent_kind,
    conversation?.llm_available_efforts,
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
      return profileSavedEffort;
    }
    const rawCurrent =
      conversation?.llm_available_efforts &&
      conversation.llm_available_efforts.length > 0
        ? (conversation.llm_current_effort ?? null)
        : backend.kind === "cloud"
          ? (cloudRuntimeQuery.data?.current_effort ?? null)
          : null;
    return rawCurrent &&
      effortChoices.some((choice) => choice.value === rawCurrent)
      ? rawCurrent
      : null;
  }, [
    backend.kind,
    cloudRuntimeQuery.data?.current_effort,
    conversation?.llm_available_efforts,
    conversation?.llm_current_effort,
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
    if (isInConversation || (isHome && profileSavedEffort === null)) {
      return {
        value: null,
        label: t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT),
      };
    }
    return null;
  }, [effortChoices.length, isHome, isInConversation, profileSavedEffort, t]);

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
        if (next === null || next === profileSavedEffort) {
          setHomeReasoningSelection(null);
        } else {
          setHomeReasoningSelection({ profileName, effort: next });
        }
        return;
      }
      if (!conversationId) return;
      try {
        await switchReasoningEffort.mutateAsync({
          conversationId,
          effort: next,
          profileName,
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
