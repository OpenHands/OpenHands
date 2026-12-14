import { OpenHandsEvent } from "#/types/agent-server/core";
import {
  isActionEvent,
  isMessageEvent,
  isObservationEvent,
  isUserMessageEvent,
} from "#/types/agent-server/type-guards";
import type { RenderedItem } from "./group-events";

const isUserMessageItem = (item: RenderedItem) =>
  item.kind === "single" && isUserMessageEvent(item.event);

const isAskCard = (event: OpenHandsEvent) =>
  isObservationEvent(event) && event.observation.kind === "AskUserObservation";

/**
 * True for the row that ends a turn: the agent's reply, its `finish` text, or
 * the question it stopped on.
 */
const endsTurn = (item: RenderedItem) => {
  if (item.kind !== "single") return false;
  const { event } = item;
  if (isMessageEvent(event)) return event.source === "agent";
  if (isActionEvent(event)) return event.action.kind === "FinishAction";
  return isAskCard(event);
};

interface HideFinishedStepsOptions {
  /**
   * True while the last turn is not over: the agent works on it, or it is
   * paused, waits for approval or stopped on an error. It then stays whole,
   * even when the row it waits on has no place in the chat.
   */
  lastTurnOpen: boolean;
  /** Rows that must stay visible, such as a pending secret request's call. */
  keep?: (item: RenderedItem) => boolean;
}

/**
 * The quiet view: in each finished turn, only the user's message and the
 * message that ended the turn remain; the steps and notes between them are
 * not shown.
 *
 * A turn is finished when its last row is an agent reply, `finish` or
 * question card. A turn that goes on past its last reply (a step waits for
 * approval, or an error stopped it) and a last turn that is not over stay
 * whole, so the user sees what it is doing and why it stopped. Question cards and rows `keep` names stay too.
 */
export const hideFinishedSteps = (
  items: RenderedItem[],
  { lastTurnOpen, keep = () => false }: HideFinishedStepsOptions,
): RenderedItem[] => {
  let turnStart = items.findIndex(isUserMessageItem);
  if (turnStart < 0) return items;
  const result = items.slice(0, turnStart);

  while (turnStart < items.length) {
    let turnEnd = turnStart + 1;
    while (turnEnd < items.length && !isUserMessageItem(items[turnEnd])) {
      turnEnd += 1;
    }
    const body = items.slice(turnStart + 1, turnEnd);
    let lastIndex = body.length - 1;
    while (lastIndex >= 0 && !endsTurn(body[lastIndex])) lastIndex -= 1;

    result.push(items[turnStart]);
    // Rows after the last reply mean the turn did not end on it: a step
    // waits for approval, or an error stopped it. Such a turn stays whole.
    const endedOnReply = lastIndex >= 0 && lastIndex === body.length - 1;
    if (!endedOnReply || (turnEnd === items.length && lastTurnOpen)) {
      result.push(...body);
    } else {
      result.push(
        ...body
          .slice(0, lastIndex)
          .filter(
            (item) =>
              keep(item) || (item.kind === "single" && isAskCard(item.event)),
          ),
        ...body.slice(lastIndex),
      );
    }
    turnStart = turnEnd;
  }
  return result;
};
