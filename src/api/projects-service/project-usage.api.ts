import { AgentServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "../agent-server-client-options";

/**
 * A project's usage (`GET /api/projects/{id}/usage`).
 *
 * The route and its typed `ProjectsClient.getUsage` are in the Agent Server
 * and its TypeScript client but not in a released package yet. Until one is,
 * this file calls the route through `AgentServerClient.request` and copies
 * the client's types; both go when the package carries them. A server
 * without the route answers 404, an `HttpError` like any other.
 */

/** Usage summed over some ledgers; amounts in different currencies are never added. */
export interface ProjectSpend {
  model_name: string | null;
  /** The cost when it is in one currency; `null` when it mixes currencies. */
  cost: number | null;
  /** ISO 4217 code of `cost`; `null` with `cost`. */
  currency: string | null;
  /** The cost per ISO 4217 currency code. */
  cost_by_currency: Record<string, number>;
  /** `false` when some tokens came with no cost: the cost leaves them out. */
  priced: boolean;
  accumulated_token_usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    cache_read_tokens: number;
    cache_write_tokens: number;
  } | null;
}

/** One member conversation's LLM usage, all its models together. */
export interface ProjectConversationUsage {
  conversation_id: string;
  title: string | null;
  /** Whether this is the project's coordinator. */
  coordinator: boolean;
  /** `null` when the server can't read the conversation's saved state. */
  usage: ProjectSpend | null;
}

/**
 * What a project has cost: every member's usage summed, by model, and a row
 * per member (the coordinator first, then the costliest). Resolved and
 * archived members count.
 */
export interface ProjectUsage {
  project_id: string;
  total: ProjectSpend;
  /** `false` when some member's usage couldn't be read; `total` leaves it out. */
  complete: boolean;
  models: ProjectSpend[];
  conversations: ProjectConversationUsage[];
}

export async function fetchProjectUsage(
  projectKey: string,
): Promise<ProjectUsage> {
  const client = new AgentServerClient(getAgentServerClientOptions());
  try {
    return await client.request<ProjectUsage>({
      method: "GET",
      path: `/api/projects/${encodeURIComponent(projectKey)}/usage`,
      responseType: "json",
    });
  } finally {
    client.close();
  }
}
