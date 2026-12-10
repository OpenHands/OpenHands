import { useMutation, useQueryClient } from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { invalidateConversationQueries } from "./conversation-mutation-utils";

interface SwitchReasoningEffortVars {
  conversationId: string;
  profileName: string;
  effort: string | null;
  runtime?: ConversationRuntimeContext | null;
}

export const SWITCH_REASONING_EFFORT_MUTATION_KEY = ["switch-reasoning-effort"];

export const useSwitchReasoningEffort = () => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationKey: SWITCH_REASONING_EFFORT_MUTATION_KEY,
    mutationFn: ({
      conversationId,
      profileName,
      effort,
      runtime,
    }: SwitchReasoningEffortVars) =>
      AgentServerConversationService.switchReasoningEffort(
        conversationId,
        profileName,
        effort,
        runtime,
      ),
    onSuccess: (_data, { conversationId }) => {
      invalidateConversationQueries(queryClient, conversationId);
    },
  });
};
