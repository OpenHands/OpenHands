import { useMutation, useQueryClient } from "@tanstack/react-query";
import { sendAllHandsMessage } from "#/api/cloud/all-hands-service.api";
import { allHandsStateQueryKey } from "#/hooks/query/use-all-hands";

/**
 * Send a follow-up message to a conversation that has All Hands Mode on. The
 * backend queues it and runs it when the agent is free.
 */
export const useSendAllHandsMessage = (conversationId?: string) => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (text: string) => {
      if (!conversationId) throw new Error("Conversation ID is required");
      return sendAllHandsMessage(conversationId, text);
    },
    onSuccess: () => {
      // The answer says "queued"; the state says whether it already started.
      queryClient.invalidateQueries({
        queryKey: allHandsStateQueryKey(conversationId),
      });
    },
  });
};
