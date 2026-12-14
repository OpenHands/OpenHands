const ALLOWED_PROTOCOLS = new Set(["http:", "https:"]);

/**
 * Helper function to transform VS Code URLs
 *
 * This function checks if a VS Code URL points to localhost and replaces it with
 * the current window's hostname if they don't match. URLs that do not parse or
 * are not http(s) are rejected, since the value comes from the backend and is
 * opened in a new tab.
 *
 * @param vsCodeUrl The original VS Code URL from the backend
 * @returns The transformed URL with the correct hostname, or null if rejected
 */
export function transformVSCodeUrl(vsCodeUrl: string | null): string | null {
  if (!vsCodeUrl) return null;

  let url: URL;
  try {
    url = new URL(vsCodeUrl);
  } catch {
    return null;
  }

  if (!ALLOWED_PROTOCOLS.has(url.protocol)) return null;

  // Check if the URL points to localhost
  if (
    url.hostname === "localhost" &&
    window.location.hostname !== "localhost"
  ) {
    // Replace localhost with the current hostname
    url.hostname = window.location.hostname;
    return url.toString();
  }

  return vsCodeUrl;
}

/**
 * Reads the `tkn` query parameter from a URL returned by the agent-server's
 * `/api/vscode/url`.
 */
export function getEditorToken(agentServerUrl: string | null): string | null {
  if (!agentServerUrl) return null;
  return new URL(agentServerUrl).searchParams.get("tkn");
}

/**
 * Replaces the `tkn` of a Cloud-computed VS Code URL with the editor token the
 * runtime advertises. Cloud builds the URL with the session API key, but since
 * agent-server v1.67.0 the editor accepts only its own per-process token and
 * answers 401 to anything else.
 *
 * @param exposedUrl The `VSCODE` entry of the sandbox's `exposed_urls`
 * @param token The editor token reported by the runtime, if any
 * @returns The URL carrying the editor token, or null without a token
 */
export function withEditorToken(
  exposedUrl: string,
  token: string | null,
): string | null {
  if (!token) return null;
  const url = new URL(exposedUrl);
  url.searchParams.set("tkn", token);
  return url.toString();
}
