import { useCallback, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import ProfilesService, {
  type ProfileDetailResponse,
  type SaveProfileRequest,
} from "#/api/profiles-service/profiles-service.api";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import {
  CONFIG_CACHE_OPTIONS,
  LLM_PROFILES_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { useSaveLlmProfile } from "#/hooks/mutation/use-save-llm-profile";
import { useSwitchLlmProfileAndLog } from "#/hooks/mutation/use-switch-llm-profile-and-log";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { I18nKey } from "#/i18n/declaration";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

export type LlmReasoningEffort = "low" | "medium" | "high" | "xhigh";

export const LLM_REASONING_EFFORT_OPTIONS: readonly LlmReasoningEffort[] = [
  "low",
  "medium",
  "high",
  "xhigh",
];

const REASONING_EFFORT_I18N_KEYS: Record<LlmReasoningEffort, I18nKey> = {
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
    normalized === "low" ||
    normalized === "medium" ||
    normalized === "high" ||
    normalized === "xhigh"
  ) {
    return normalized;
  }
  return null;
}

export interface UseLlmProfileReasoningEffortOptions {
  profileName: string | null;
  canSwitchProfile: boolean;
  enabled: boolean;
}

export interface LlmProfileReasoningEffortState {
  reasoningEffort: LlmReasoningEffort | null;
  canEditEffort: boolean;
  isUpdating: boolean;
  setReasoningEffort: (next: LlmReasoningEffort | null) => Promise<void>;
}

/**
 * Reads and updates `reasoning_effort` on the active OpenHands LLM profile.
 * Preserves existing encrypted secrets when saving and re-applies the profile
 * live when inside an active conversation.
 */
export function useLlmProfileReasoningEffort({
  profileName,
  canSwitchProfile,
  enabled,
}: UseLlmProfileReasoningEffortOptions): LlmProfileReasoningEffortState {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const { backend, orgId } = useActiveBackend();
  const canManageOrgProfiles = useCanManageOrgProfiles();
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const saveLlmProfile = useSaveLlmProfile();
  const { switchAndLog } = useSwitchLlmProfileAndLog();
  const [isUpdating, setIsUpdating] = useState(false);

  const isTaskRoute = conversationId?.startsWith("task-") ?? false;
  const queryKey = useMemo(
    () => LLM_PROFILES_QUERY_KEYS.detail(backend.id, orgId, profileName ?? ""),
    [backend.id, orgId, profileName],
  );

  const detailQuery = useQuery({
    queryKey,
    queryFn: () => ProfilesService.getProfile(profileName as string),
    enabled: Boolean(enabled && profileName && !isTaskRoute),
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

  const reasoningEffort = normalizeReasoningEffort(
    (detailQuery.data?.config as Record<string, unknown> | undefined)
      ?.reasoning_effort,
  );

  const canEditEffort = Boolean(
    profileName &&
    canSwitchProfile &&
    !isTaskRoute &&
    (backend.kind !== "cloud" || canManageOrgProfiles),
  );

  const setReasoningEffort = useCallback(
    async (next: LlmReasoningEffort | null) => {
      if (
        !profileName ||
        !canEditEffort ||
        isUpdating ||
        next === reasoningEffort
      ) {
        return;
      }
      setIsUpdating(true);
      try {
        // Fetch encrypted secrets before saving so the stored API key is preserved.
        const detail = await ProfilesService.getProfile(
          profileName,
          "encrypted",
        );
        const baseConfig = (detail.config ?? {}) as Record<string, unknown>;
        const updatedConfig: Record<string, unknown> = {
          ...baseConfig,
          reasoning_effort: next,
        };
        await saveLlmProfile.mutateAsync({
          name: profileName,
          request: {
            llm: updatedConfig as unknown as SaveProfileRequest["llm"],
            include_secrets: true,
          },
        });
        queryClient.setQueryData<ProfileDetailResponse | undefined>(
          queryKey,
          (previous) =>
            previous
              ? {
                  ...previous,
                  config: {
                    ...(previous.config ?? {}),
                    reasoning_effort: next,
                  },
                }
              : {
                  ...detail,
                  config: updatedConfig,
                },
        );
        if (conversationId && !isTaskRoute) {
          if (activeConversationRuntime) {
            switchAndLog(
              conversationId,
              profileName,
              activeConversationRuntime,
            );
          } else {
            switchAndLog(conversationId, profileName);
          }
        }
      } catch (error) {
        console.error("Failed to update reasoning effort:", error);
        displayErrorToast(t(I18nKey.ERROR$GENERIC));
      } finally {
        setIsUpdating(false);
      }
    },
    [
      activeConversationRuntime,
      canEditEffort,
      conversationId,
      isTaskRoute,
      isUpdating,
      profileName,
      queryClient,
      queryKey,
      reasoningEffort,
      saveLlmProfile,
      switchAndLog,
      t,
    ],
  );

  return {
    reasoningEffort,
    canEditEffort,
    isUpdating,
    setReasoningEffort,
  };
}
