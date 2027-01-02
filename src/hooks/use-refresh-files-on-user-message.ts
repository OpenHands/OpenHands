import { useEffect } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useEventStore } from "#/stores/use-event-store";
import { isUserMessageEvent } from "#/types/agent-server/type-guards";

/**
 * Lists the workspace again whenever the user sends a message. Files the user
 * attaches are uploaded just before their message, and nothing else tells the
 * listing about them: the file auto-refresh only follows what the agent does.
 *
 * Mount it where a newly added file must show up at once.
 */
export function useRefreshFilesOnUserMessage(): void {
  const queryClient = useQueryClient();
  const lastUserMessageId = useEventStore((state) => {
    for (let index = state.events.length - 1; index >= 0; index -= 1) {
      const event = state.events[index];
      if (isUserMessageEvent(event)) return event.id;
    }
    return null;
  });

  useEffect(() => {
    if (lastUserMessageId === null) return;
    queryClient.invalidateQueries({ queryKey: ["workspace-files"] });
  }, [lastUserMessageId, queryClient]);
}
