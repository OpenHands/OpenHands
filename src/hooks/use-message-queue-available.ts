import { useIsExperimentalFeatureEnabled } from "#/hooks/query/use-experimental-features";
import { useAgentState } from "#/hooks/use-agent-state";
import { useConversationStore } from "#/stores/conversation-store";
import { AgentState } from "#/types/agent-state";

/** The experimental switch for queueing messages until the turn ends. */
export const MESSAGE_QUEUE_FEATURE_KEY = "message_queue";

/**
 * Whether the composer offers "Send when it finishes" and "Stop and send":
 * the switch is on and the agent is working on a turn. Plan mode sends to the
 * planner, whose queue the composer does not show, so it keeps plain Send.
 */
export function useMessageQueueAvailable(): boolean {
  const enabled = useIsExperimentalFeatureEnabled(MESSAGE_QUEUE_FEATURE_KEY);
  const { curAgentState } = useAgentState();
  const conversationMode = useConversationStore((s) => s.conversationMode);
  return (
    enabled &&
    curAgentState === AgentState.RUNNING &&
    conversationMode !== "plan"
  );
}
