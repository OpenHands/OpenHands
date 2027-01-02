import { getApiErrorBody } from "./api-error-message";

export const CYBER_RUN_REFUSED_CODE = "cyber_run_refused";

/** Why the server did not start a security test, and for which hostname. */
export interface CyberRunRefusal {
  reason: string;
  hostname: string | null;
}

/**
 * The server's refusal to start a security test, when `error` is one. The
 * server checks a domain's verification again right before every test.
 */
export function getCyberRunRefusal(error: unknown): CyberRunRefusal | null {
  const body = getApiErrorBody(error);
  if (!body || typeof body !== "object") return null;
  const { detail } = body as { detail?: unknown };
  if (!detail || typeof detail !== "object" || Array.isArray(detail))
    return null;
  const { code, reason, hostname } = detail as Record<string, unknown>;
  if (code !== CYBER_RUN_REFUSED_CODE || typeof reason !== "string")
    return null;
  return { reason, hostname: typeof hostname === "string" ? hostname : null };
}
