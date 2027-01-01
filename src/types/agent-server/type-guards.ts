import { AUTOMATION_FORM_UPDATE_TOOL_NAME } from "#/constants/automation-form";
import {
  CANVAS_UI_CLIENT_TOOL_NAME,
  LEGACY_CANVAS_UI_TOOL_NAME,
} from "#/constants/canvas-ui";
import { LAUNCH_CHILD_CONVERSATION_TOOL_NAME } from "#/constants/child-conversation";
import { REQUEST_SECRET_TOOL_NAME } from "#/constants/secret-request";

import {
  OpenHandsEvent,
  ObservationEvent,
  BaseEvent,
  ExecuteBashAction,
  TerminalAction,
  ExecuteBashObservation,
  PlanningFileEditorObservation,
  TerminalObservation,
  BrowserObservation,
  BrowserNavigateAction,
  SwitchLLMObservation,
  ClassifyAndSwitchLLMObservation,
  AutomationFormUpdateAction,
  CanvasUIAction,
  LaunchChildConversationAction,
  RequestSecretAction,
  SourceType,
} from "./core";
import {
  AgentErrorEvent,
  UserRejectObservation,
} from "./core/events/observation-event";
import { MessageEvent } from "./core/events/message-event";
import { ActionEvent } from "./core/events/action-event";
import {
  ConversationStateUpdateEvent,
  ConversationStateUpdateEventAgentStatus,
  ConversationStateUpdateEventFullState,
  ConversationStateUpdateEventStats,
  ConversationStateUpdateEventGoal,
  ConversationErrorEvent,
  ServerErrorEvent,
} from "./core/events/conversation-state-event";
import { HookExecutionEvent } from "./core/events/hook-execution-event";
import { ACPToolCallEvent } from "./core/events/acp-tool-call-event";
import { StreamingDeltaEvent } from "./core/events/streaming-delta-event";
import { SystemPromptEvent } from "./core/events/system-event";
import { CondensationEvent } from "./core/events/condensation-event";

// Every event source the typescript-client contract allows. `satisfies`
// keeps this list in step with the client's EventSource union.
const EVENT_SOURCES = {
  agent: true,
  user: true,
  environment: true,
  system: true,
  hook: true,
} as const satisfies Record<SourceType, true>;

function isEventSource(value: string): value is SourceType {
  return Object.hasOwn(EVENT_SOURCES, value);
}

/**
 * Type guard to check if an unknown value is a valid BaseEvent
 * @param value - The value to check
 * @returns true if the value is a valid BaseEvent
 */
export function isBaseEvent(value: unknown): value is BaseEvent {
  return (
    value !== null &&
    typeof value === "object" &&
    "id" in value &&
    "timestamp" in value &&
    "source" in value &&
    typeof value.id === "string" &&
    value.id.length > 0 &&
    typeof value.timestamp === "string" &&
    value.timestamp.length > 0 &&
    typeof value.source === "string" &&
    isEventSource(value.source)
  );
}

/**
 * Type guard function to check if an event is an observation event
 */
export const isObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent =>
  event.source === "environment" &&
  "action_id" in event &&
  "observation" in event &&
  event.observation !== null &&
  typeof event.observation === "object" &&
  "kind" in event.observation;

/**
 * Type guard function to check if an event is a user reject observation
 * (an action rejected in confirmation mode or blocked by a PreToolUse hook)
 */
export const isUserRejectObservation = (
  event: OpenHandsEvent,
): event is UserRejectObservation =>
  event.source === "environment" &&
  "action_id" in event &&
  "rejection_reason" in event;

/**
 * Type guard function to check if an event is an agent error event
 */
export const isAgentErrorEvent = (
  event: OpenHandsEvent,
): event is AgentErrorEvent =>
  event.source === "agent" &&
  "tool_name" in event &&
  "tool_call_id" in event &&
  "error" in event &&
  typeof event.tool_name === "string" &&
  typeof event.tool_call_id === "string" &&
  typeof event.error === "string";

/**
 * Type guard function to check if an event is a message event (user or assistant)
 */
export const isMessageEvent = (event: OpenHandsEvent): event is MessageEvent =>
  "llm_message" in event &&
  typeof event.llm_message === "object" &&
  event.llm_message !== null &&
  "role" in event.llm_message &&
  "content" in event.llm_message;

/**
 * Type guard function to check if an event is a user message event
 */
export const isUserMessageEvent = (
  event: OpenHandsEvent,
): event is MessageEvent =>
  isMessageEvent(event) && event.llm_message.role === "user";

/**
 * Type guard function to check if an event is an action event
 */
export const isActionEvent = (event: OpenHandsEvent): event is ActionEvent =>
  event.source === "agent" &&
  "action" in event &&
  event.action !== null &&
  typeof event.action === "object" &&
  "kind" in event.action &&
  "tool_name" in event &&
  "tool_call_id" in event &&
  typeof event.tool_name === "string" &&
  typeof event.tool_call_id === "string";

/**
 * Type guard function to check if an action event is an ExecuteBashAction
 */
export const isExecuteBashActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<ExecuteBashAction | TerminalAction> =>
  isActionEvent(event) &&
  (event.action.kind === "ExecuteBashAction" ||
    event.action.kind === "TerminalAction");

/**
 * Type guard function to check if an observation event contains terminal output
 */
export const isExecuteBashObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent<ExecuteBashObservation | TerminalObservation> =>
  isObservationEvent(event) &&
  (event.observation.kind === "ExecuteBashObservation" ||
    event.observation.kind === "TerminalObservation");

/**
 * Type guard function to check if an observation event is a PlanningFileEditorObservation
 */
export const isPlanningFileEditorObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent<PlanningFileEditorObservation> =>
  isObservationEvent(event) &&
  event.observation.kind === "PlanningFileEditorObservation";

/**
 * Type guard function to check if an observation event is a BrowserObservation
 */
export const isBrowserObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent<BrowserObservation> =>
  isObservationEvent(event) && event.observation.kind === "BrowserObservation";

/**
 * Type guard function to check if an observation event is a SwitchLLMObservation
 */
export const isSwitchLLMObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent<SwitchLLMObservation> =>
  isObservationEvent(event) &&
  event.observation.kind === "SwitchLLMObservation";

/**
 * Type guard for router-driven model switches (Router/meta-profile classifier).
 * Mirrors isSwitchLLMObservationEvent — same UI semantics, different tool.
 */
export const isClassifyAndSwitchLLMObservationEvent = (
  event: OpenHandsEvent,
): event is ObservationEvent<ClassifyAndSwitchLLMObservation> =>
  isObservationEvent(event) &&
  event.observation.kind === "ClassifyAndSwitchLLMObservation";

/**
 * Type guard function to check if an action event is a BrowserNavigateAction
 */
export const isBrowserNavigateActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<BrowserNavigateAction> =>
  isActionEvent(event) && event.action.kind === "BrowserNavigateAction";

/**
 * Type guard for Canvas UI tool ActionEvents.
 *
 * Discriminating on tool_name supports legacy CanvasUIAction events and the
 * SDK-generated action kind without leaking that generated name here.
 */
export const isCanvasUIActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<CanvasUIAction> =>
  isActionEvent(event) &&
  (event.tool_name === LEGACY_CANVAS_UI_TOOL_NAME ||
    event.tool_name === CANVAS_UI_CLIENT_TOOL_NAME);

export const isAutomationFormUpdateActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<AutomationFormUpdateAction> =>
  isActionEvent(event) && event.tool_name === AUTOMATION_FORM_UPDATE_TOOL_NAME;

/**
 * Type guard for launch-child-conversation tool ActionEvents.
 *
 * Discriminates on tool_name, like `isCanvasUIActionEvent`, so the
 * SDK-generated action kind stays contained in the constants module.
 */
export const isLaunchChildConversationActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<LaunchChildConversationAction> =>
  isActionEvent(event) &&
  event.tool_name === LAUNCH_CHILD_CONVERSATION_TOOL_NAME;

/** Type guard for request-secret tool ActionEvents. */
export const isRequestSecretActionEvent = (
  event: OpenHandsEvent,
): event is ActionEvent<RequestSecretAction> =>
  isActionEvent(event) && event.tool_name === REQUEST_SECRET_TOOL_NAME;

/**
 * Type guard function to check if an event is a system prompt event
 */
export const isSystemPromptEvent = (
  event: OpenHandsEvent,
): event is SystemPromptEvent =>
  event.source === "agent" &&
  "system_prompt" in event &&
  "tools" in event &&
  typeof event.system_prompt === "object" &&
  Array.isArray(event.tools);

/**
 * Type guard function to check if an event is a conversation state update event
 */
export const isConversationStateUpdateEvent = (
  event: OpenHandsEvent,
): event is ConversationStateUpdateEvent =>
  "kind" in event && event.kind === "ConversationStateUpdateEvent";

export const isFullStateConversationStateUpdateEvent = (
  event: ConversationStateUpdateEvent,
): event is ConversationStateUpdateEventFullState => event.key === "full_state";

export const isAgentStatusConversationStateUpdateEvent = (
  event: ConversationStateUpdateEvent,
): event is ConversationStateUpdateEventAgentStatus =>
  event.key === "execution_status";

export const isStatsConversationStateUpdateEvent = (
  event: ConversationStateUpdateEvent,
): event is ConversationStateUpdateEventStats => event.key === "stats";

export const isGoalConversationStateUpdateEvent = (
  event: ConversationStateUpdateEvent,
): event is ConversationStateUpdateEventGoal => event.key === "goal";

/**
 * Type guard function to check if an event is a conversation error event
 */
export const isConversationErrorEvent = (
  event: OpenHandsEvent,
): event is ConversationErrorEvent =>
  "kind" in event && event.kind === "ConversationErrorEvent";

/**
 * Type guard function to check if an event is a server error event
 */
export const isServerErrorEvent = (
  event: OpenHandsEvent,
): event is ServerErrorEvent =>
  "kind" in event && event.kind === "ServerErrorEvent";

/**
 * Type guard function to check if an event is a displayable error event
 * (ConversationErrorEvent or ServerErrorEvent) - both should show as error banners
 */
export const isDisplayableErrorEvent = (event: OpenHandsEvent): boolean =>
  isConversationErrorEvent(event) || isServerErrorEvent(event);

/**
 * Type guard function to check if an event is a hook execution event
 */
export const isHookExecutionEvent = (
  event: OpenHandsEvent,
): event is HookExecutionEvent =>
  "kind" in event && event.kind === "HookExecutionEvent";

/**
 * Type guard function to check if an event is an ACP tool call event
 */
export const isACPToolCallEvent = (
  event: OpenHandsEvent,
): event is ACPToolCallEvent =>
  "kind" in event && event.kind === "ACPToolCallEvent";

export const isStreamingDeltaEvent = (
  event: OpenHandsEvent,
): event is StreamingDeltaEvent =>
  "kind" in event && event.kind === "StreamingDeltaEvent";

/**
 * Type guard for condensation completion events (history was compacted).
 */
export const isCondensationEvent = (
  event: OpenHandsEvent,
): event is CondensationEvent =>
  "kind" in event && event.kind === "Condensation";

// =============================================================================
// COMPATIBILITY TYPE GUARDS
// =============================================================================

/**
 * Type guard to check if an event is an agent-server OpenHandsEvent.
 * Uses isBaseEvent to validate the complete event structure.
 */
export function isAgentServerEvent(event: unknown): event is OpenHandsEvent {
  return isBaseEvent(event);
}

export const isSubAgentConfirmationRequestEvent = (
  event: OpenHandsEvent,
): event is import("./core/events/subagent-confirmation-event").SubAgentConfirmationRequestEvent => {
  const candidate = event as unknown as Record<string, unknown>;
  return (
    typeof candidate.sub_conversation_id === "string" &&
    Array.isArray(candidate.actions) &&
    !("outcome" in candidate)
  );
};

export const isSubAgentConfirmationResolvedEvent = (
  event: OpenHandsEvent,
): event is import("./core/events/subagent-confirmation-event").SubAgentConfirmationResolvedEvent => {
  const candidate = event as unknown as Record<string, unknown>;
  return (
    typeof candidate.sub_conversation_id === "string" &&
    typeof candidate.outcome === "string" &&
    Array.isArray(candidate.action_ids)
  );
};
