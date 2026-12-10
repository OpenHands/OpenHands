import { useMutation, useQueryClient } from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { CONVERSATION_CONFIGURATION_QUERY_KEYS } from "#/hooks/query/query-keys";
import {
  invalidateConversationQueries,
  patchConversationInCache,
} from "./conversation-mutation-utils";

export interface SwitchReasoningEffortVars {
  conversationId: string;
  effort: string | null;
  profileName?: string | null;
  runtime?: ConversationRuntimeContext | null;
}

export const SWITCH_REASONING_EFFORT_MUTATION_KEY = ["switch-reasoning-effort"];

/**
 * Conversation-scoped native OpenHands reasoning-effort switch
 * (software-agent-sdk#7446). Updates the conversation's live LLM without
 * mutating the saved LLM profile.
 */
export const useSwitchReasoningEffort = () => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationKey: SWITCH_REASONING_EFFORT_MUTATION_KEY,
    mutationFn: ({
      conversationId,
      effort,
      profileName,
      runtime,
    }: SwitchReasoningEffortVars) =>
      AgentServerConversationService.switchReasoningEffort(
        conversationId,
        effort,
        { profileName, runtime },
      ),
    onSuccess: (_data, { conversationId, effort }) => {
      patchConversationInCache(queryClient, conversationId, {
        llm_current_effort: effort,
      });
      invalidateConversationQueries(queryClient, conversationId);
      queryClient.invalidateQueries({
        queryKey: [
          ...CONVERSATION_CONFIGURATION_QUERY_KEYS.llmSessionRuntimeAll,
          conversationId,
        ],
      });
    },
  });
};
