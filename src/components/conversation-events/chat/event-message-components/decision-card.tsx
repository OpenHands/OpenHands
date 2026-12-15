import React from "react";
import { HttpError, type UserInputAnswer } from "@openhands/typescript-client";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Check } from "lucide-react";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import {
  experimentalFeaturesQueryKey,
  useIsExperimentalFeatureEnabled,
} from "#/hooks/query/use-experimental-features";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { useEventStore } from "#/stores/use-event-store";
import type { AskUserAction } from "#/types/agent-server/core/base/action";
import { isMessageEvent } from "#/types/agent-server/type-guards";
import {
  type DecisionClosure,
  isCardAnswerEvent,
  readCardAnswer,
} from "#/utils/decision-closures";
import {
  MessageReactions,
  useMessageReactions,
} from "#/components/features/chat/message-reactions";
import { formControlMultilineFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

export const ASK_USER_EXPERIMENTAL_FEATURE = "ask_user";

export const DecisionCard = React.memo(function DecisionCard({
  askId,
  action,
  planner,
  closure,
  readOnly = false,
}: {
  askId: string;
  action: AskUserAction;
  planner: boolean;
  closure?: DecisionClosure;
  /** A shared, read-only view: the card shows its state but takes no answer. */
  readOnly?: boolean;
}) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const { backend } = useActiveBackend();
  const enabled = useIsExperimentalFeatureEnabled(
    ASK_USER_EXPERIMENTAL_FEATURE,
  );
  const queryClient = useQueryClient();
  const [text, setText] = React.useState("");
  const [sending, setSending] = React.useState(false);
  const [errorKey, setErrorKey] = React.useState<I18nKey>();
  /** What the user sent, once the server saved it. */
  const [saved, setSaved] = React.useState<"answer" | "skip">();
  const inFlight = React.useRef(false);
  const textId = React.useId();
  const questionId = React.useId();
  const closing = closure?.closing;
  // The answer's generated message is hidden from the chat, so its
  // reactions (the agent's 👀 when it picks the answer up) show here.
  const reactions = useMessageReactions(closure?.delivery?.id, "user", {
    isFromPlanningAgent: planner,
  });
  const read =
    closing && isCardAnswerEvent(closing) ? readCardAnswer(closing) : undefined;
  const answer = read?.requestId === askId ? read : undefined;
  const answeredInChat = closing && isMessageEvent(closing);
  const pending = !closing && !saved;
  const canAnswer =
    pending && enabled && !planner && !readOnly && !!conversationId;

  /** Pick an option (with any words), send the words alone, or skip. */
  const submit = async (choice?: string | "skip") => {
    const words = text.trim();
    if (!canAnswer || inFlight.current || (choice === undefined && !words))
      return;
    const content = {
      ...(choice === undefined || choice === "skip" ? {} : { choice }),
      ...(words ? { words } : {}),
    };
    const body: UserInputAnswer =
      choice === "skip" ? { action: "decline" } : { action: "accept", content };
    const store = useEventStore.getState();
    const scope = store.loadedConversationScope;
    inFlight.current = true;
    setSending(true);
    setErrorKey(undefined);
    try {
      const answerEvent = await AgentServerConversationService.answerUserInput(
        conversationId,
        askId,
        body,
        conversation?.id === conversationId
          ? {
              conversationUrl: conversation.conversation_url ?? null,
              sessionApiKey: conversation.session_api_key ?? null,
            }
          : undefined,
      );
      const current = useEventStore.getState();
      if (
        current.loadedConversationId === conversationId &&
        current.loadedConversationScope === scope
      ) {
        current.addEvent(answerEvent);
      }
      setSaved(choice === "skip" ? "skip" : "answer");
    } catch (error) {
      const capacity = error instanceof HttpError && error.status === 429;
      if (capacity) setSaved(choice === "skip" ? "skip" : "answer");
      setErrorKey(
        capacity
          ? I18nKey.ASK_USER$SAVED_NOT_RUNNING
          : I18nKey.ASK_USER$SEND_FAILED,
      );
      void queryClient.invalidateQueries({
        queryKey: ["conversation-history", conversationId],
      });
      if (error instanceof HttpError && error.status === 409) {
        void queryClient.invalidateQueries({
          queryKey: experimentalFeaturesQueryKey(backend),
        });
      }
    } finally {
      inFlight.current = false;
      setSending(false);
    }
  };

  return (
    <section
      aria-labelledby={questionId}
      data-testid="decision-card"
      className="mt-4 min-w-0 rounded-xl border border-border bg-surface p-4 text-sm text-contrast"
    >
      <h3 id={questionId} className="mb-3 font-medium wrap-anywhere">
        {action.question}
      </h3>
      {canAnswer ? (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void submit();
          }}
          className="flex flex-col gap-3"
          aria-busy={sending}
        >
          <fieldset
            disabled={sending}
            aria-labelledby={questionId}
            className="flex min-w-0 flex-col gap-2"
          >
            {action.options.map((option, index) => (
              <button
                key={index}
                type="button"
                onClick={() => void submit(option.label)}
                className="min-w-0 cursor-pointer rounded-lg border border-control p-3 text-start focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus hover:bg-interactive-hover disabled:cursor-wait disabled:opacity-60"
              >
                <span className="min-w-0 wrap-anywhere">
                  <span className="font-medium">{option.label}</span>
                  {action.recommended === index && (
                    <span className="ml-2 text-xs text-muted">
                      {t(I18nKey.ASK_USER$RECOMMENDED)}
                    </span>
                  )}
                  {option.consequence && (
                    <span className="mt-1 block text-muted">
                      {option.consequence}
                    </span>
                  )}
                </span>
              </button>
            ))}
          </fieldset>
          <div className="flex flex-col gap-1.5">
            <label htmlFor={textId} className="text-muted">
              {t(I18nKey.ASK_USER$YOUR_WORDS)}
            </label>
            <textarea
              id={textId}
              rows={2}
              value={text}
              disabled={sending}
              onChange={(event) => setText(event.target.value)}
              className={formControlMultilineFieldClassName}
            />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <BrandButton
              variant="primary"
              type="submit"
              isDisabled={sending || !text.trim()}
              aria-busy={sending}
              className="focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
            >
              {t(I18nKey.ASK_USER$SEND)}
            </BrandButton>
            <BrandButton
              variant="secondary"
              type="button"
              testId="decision-card-skip"
              isDisabled={sending}
              onClick={() => void submit("skip")}
              className="focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
            >
              {t(I18nKey.ASK_USER$SKIP)}
            </BrandButton>
          </div>
        </form>
      ) : (
        <div className="flex flex-col gap-2">
          {action.options.map((option, index) => (
            <div
              key={index}
              className={cn(
                "wrap-anywhere",
                answer?.label === option.label ? "font-medium" : "text-muted",
              )}
            >
              {answer?.label === option.label && (
                <Check
                  className="mr-1 inline h-4 w-4"
                  role="img"
                  aria-label={t(I18nKey.ASK_USER$ANSWERED)}
                />
              )}
              {option.label}
              {pending && action.recommended === index && (
                <span className="ml-2 text-xs text-muted">
                  {t(I18nKey.ASK_USER$RECOMMENDED)}
                </span>
              )}
              {pending && option.consequence && (
                <span className="mt-1 block text-muted">
                  {option.consequence}
                </span>
              )}
            </div>
          ))}
          {answer?.words && (
            <p className="whitespace-pre-wrap wrap-anywhere">{answer.words}</p>
          )}
          <p className="text-muted" role="status">
            {t(
              answer?.skipped || (!answer && saved === "skip")
                ? I18nKey.ASK_USER$SKIPPED
                : answer || saved
                  ? I18nKey.ASK_USER$ANSWERED
                  : answeredInChat
                    ? I18nKey.ASK_USER$ANSWERED_IN_CHAT
                    : closing
                      ? I18nKey.ASK_USER$SUPERSEDED
                      : planner
                        ? I18nKey.ASK_USER$PLANNER
                        : readOnly
                          ? I18nKey.ASK_USER$WAITING
                          : I18nKey.ASK_USER$DISABLED,
            )}
          </p>
          {answer && reactions.visible && (
            <MessageReactions state={reactions} />
          )}
        </div>
      )}
      {errorKey && (!closing || saved) && (
        <p role="alert" className="mt-3 text-feedback-error">
          {t(errorKey)}
        </p>
      )}
    </section>
  );
});
