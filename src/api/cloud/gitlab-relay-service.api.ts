import { getActiveBackend } from "../backend-registry/active-store";
import type { GitLabRelayAvailability } from "../conversation-service/agent-server-conversation-service.types";
import { callCloudProxy } from "./proxy";

/**
 * Enterprise-only availability probe for the GitLab relay (broker) launch
 * mode. The app-server resolves the caller's active org (via the `X-Org-Id`
 * header the cloud client already sends for the active backend) and the
 * exact usable native GitLab OAuth route. Older deployments don't expose the
 * route (404) — callers treat any error as "relay unavailable" and keep the
 * default launch payload unchanged.
 *
 * Purely advisory: the server remains the authorization boundary and
 * re-validates `gitlab_broker` on conversation start.
 */
export const GITLAB_RELAY_AVAILABILITY_PATH =
  "/api/v1/gitlab-relay/availability";

function normalizeGitLabRelayAvailability(
  data: unknown,
): GitLabRelayAvailability {
  if (!data || typeof data !== "object") return { available: false };
  const raw = data as { available?: unknown; git_provider_id?: unknown };
  const gitProviderId =
    typeof raw.git_provider_id === "number" &&
    Number.isSafeInteger(raw.git_provider_id)
      ? raw.git_provider_id
      : null;
  // Anything other than an explicit boolean `true` is "not available" so a
  // malformed or partial response can never surface the opt-in.
  return { available: raw.available === true, git_provider_id: gitProviderId };
}

export async function getCloudGitLabRelayAvailability(): Promise<GitLabRelayAvailability> {
  const { backend } = getActiveBackend();
  if (backend.kind !== "cloud") {
    throw new Error("GitLab relay availability requires a cloud backend.");
  }
  const data = await callCloudProxy<unknown>({
    backend,
    method: "GET",
    path: GITLAB_RELAY_AVAILABILITY_PATH,
  });
  return normalizeGitLabRelayAvailability(data);
}
