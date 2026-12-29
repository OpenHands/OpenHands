import { getApiErrorBody } from "#/utils/api-error-message";

/**
 * Prefix of the `detail.code` Enterprise sends when it refuses a GitLab relay
 * (broker) launch: a stale org, route, repository access or relay outage.
 */
export const GITLAB_RELAY_ERROR_CODE_PREFIX = "gitlab_relay_";

/**
 * The Enterprise relay refusal code of a failed start request, or null.
 *
 * Classified by the server's own `detail.code`, never by HTTP status alone:
 * an ordinary 401/422 (expired session, validation) is not a relay refusal,
 * while a coded 503 (relay unavailable) is.
 */
export function getGitLabRelayRefusalCode(error: unknown): string | null {
  const body = getApiErrorBody(error);
  if (!body || typeof body !== "object") return null;
  const { detail } = body as { detail?: unknown };
  if (!detail || typeof detail !== "object" || Array.isArray(detail)) {
    return null;
  }
  const { code } = detail as { code?: unknown };
  return typeof code === "string" &&
    code.startsWith(GITLAB_RELAY_ERROR_CODE_PREFIX)
    ? code
    : null;
}
