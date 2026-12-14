import { useEffect } from "react";
import { useSuggestedReplies } from "#/hooks/query/use-intelligent-ui";
import { useComposerSuggestionStore } from "#/stores/composer-suggestion-store";

/**
 * Asks the helper model for a next message once the agent waits for the
 * user and hands the first one to the composer, which shows it as ghost
 * text; Tab takes it into the input. Nothing is sent for the user.
 */
export function SuggestedReplies({
  conversationId,
  lastEventId,
  waiting,
}: {
  conversationId: string | undefined;
  lastEventId: string | undefined;
  waiting: boolean;
}) {
  const { data, isEnabled } = useSuggestedReplies(
    conversationId,
    lastEventId,
    waiting,
  );
  const setSuggestion = useComposerSuggestionStore((s) => s.setSuggestion);
  // A disabled query can still contain the last ready Helper's reply.
  const suggestion = isEnabled ? (data?.replies[0] ?? null) : null;

  useEffect(() => {
    setSuggestion(suggestion);
  }, [suggestion, setSuggestion]);
  useEffect(() => () => setSuggestion(null), [setSuggestion]);

  return null;
}
