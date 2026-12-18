import type { ProjectConversation } from "#/api/projects-service/projects-service.api";
import { getAgentServerClientOptions } from "../agent-server-client-options";

/**
 * The intelligent interface (experimental feature `intelligent_ui`): the
 * helper model and its daily limit, set right under the feature's switch, and
 * the niceties the helper makes. Every route answers 404 while the feature is
 * off.
 *
 * Experimental: these routes ship in enyst/openhands-agent-server first, and
 * the typed `IntelligentUIClient` that mirrors them is in its TypeScript
 * client but not in a released package yet. Until one is, this file calls the
 * routes with fetch (listed in no-direct-agent-server-calls.test.ts); the
 * types below are the client's, copied, and go when the package carries them.
 */

/**
 * `off`: nothing picked · `missing`: the picked profile was deleted ·
 * `paused`: today's limit is spent · `failing`: its last calls failed.
 */
export type HelperStatus = "off" | "ready" | "missing" | "paused" | "failing";

export interface HelperInfo {
  profile: string | null;
  model: string | null;
  status: HelperStatus;
  cost_per_use: number | null;
}

export interface HelperSpend {
  today_cost: number;
  today_uses: number;
  week_cost: number;
  week_uses: number;
  last_ok_at: string | null;
  last_error: string | null;
  last_error_at: string | null;
}

export interface HelperProfileChoice {
  profile: string;
  model: string;
  cost_per_use: number | null;
}

export interface IntelligentUISettings {
  helper: HelperInfo;
  daily_limit: number;
  spend: HelperSpend;
  /** Every saved LLM profile, cheapest typical use first. */
  choices: HelperProfileChoice[];
}

/** Fields left out keep their value; `helper_profile: null` turns the helper off. */
export interface IntelligentUIUpdate {
  helper_profile?: string | null;
  daily_limit?: number;
}

export interface SuggestedReplies {
  replies: string[];
  for_event_id: string | null;
  profile: string | null;
  model: string | null;
  cost_per_use: number | null;
}

/** A board card with the helper's one-line summary (server field `summary`). */
export type SummarizedProjectConversation = ProjectConversation & {
  summary?: string | null;
};

export class IntelligentUIRequestError extends Error {
  constructor(
    public readonly status: number,
    detail: string,
  ) {
    super(detail || `Request failed with status ${status}`);
    this.name = "IntelligentUIRequestError";
  }
}

async function request<T>(
  method: "GET" | "PATCH" | "POST",
  path: string,
  body?: unknown,
): Promise<T> {
  const { host, apiKey } = getAgentServerClientOptions();
  const response = await fetch(`${host}${path}`, {
    method,
    headers: {
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(apiKey ? { "X-Session-API-Key": apiKey } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = "";
    try {
      const data = (await response.json()) as { detail?: unknown };
      detail = typeof data.detail === "string" ? data.detail : "";
    } catch {
      detail = "";
    }
    throw new IntelligentUIRequestError(response.status, detail);
  }
  return (await response.json()) as T;
}

export const intelligentUiService = {
  getSettings: () =>
    request<IntelligentUISettings>("GET", "/api/settings/intelligent-ui"),
  updateSettings: (update: IntelligentUIUpdate) =>
    request<IntelligentUISettings>(
      "PATCH",
      "/api/settings/intelligent-ui",
      update,
    ),
  testHelper: () =>
    request<{ ok: boolean; settings: IntelligentUISettings }>(
      "POST",
      "/api/settings/intelligent-ui/test",
    ),
  suggestedReplies: (conversationId: string) =>
    request<SuggestedReplies>(
      "POST",
      `/api/conversations/${encodeURIComponent(conversationId)}/suggested-replies`,
    ),
};

/** "about $0.0002", "under $0.0001", or null when the price is unknown. */
export function formatCost(dollars: number | null): string | null {
  if (dollars === null) return null;
  if (dollars === 0) return "$0";
  if (dollars < 0.0001) return "< $0.0001";
  if (dollars < 0.01) return `$${dollars.toPrecision(1)}`;
  return `$${dollars.toFixed(2)}`;
}
