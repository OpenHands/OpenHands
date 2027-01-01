import type { EventID } from "../base/common";
import type { BaseEvent } from "../base/event";

export interface SubAgentActionSummary {
  action_id: EventID;
  tool_name: string;
  arguments: Record<string, unknown>;
  security_risk?: string | null;
}

export interface SubAgentConfirmationRequestEvent extends BaseEvent {
  kind: "SubAgentConfirmationRequest";
  source: "environment";
  sub_conversation_id: string;
  task_id: string;
  subagent_type?: string;
  actions: SubAgentActionSummary[];
  parent_id?: EventID | null;
}

export interface SubAgentConfirmationResolvedEvent extends BaseEvent {
  kind: "SubAgentConfirmationResolved";
  source: "environment";
  sub_conversation_id: string;
  action_ids: EventID[];
  outcome: "approved" | "rejected" | "stale" | "interrupted" | "timeout";
  reason?: string | null;
  parent_id?: EventID | null;
}
