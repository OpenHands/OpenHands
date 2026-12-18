import type { MessageDelivery } from "#/api/conversation-service/agent-server-conversation-service.types";
import ActionType from "#/types/action-type";

export function createChatMessage(
  message: string,
  image_urls: string[],
  file_urls: string[],
  timestamp: string,
  delivery?: MessageDelivery,
) {
  const event = {
    action: ActionType.MESSAGE,
    args: {
      content: message,
      image_urls,
      file_urls,
      timestamp,
      ...(delivery ? { delivery } : {}),
    },
  };
  return event;
}
