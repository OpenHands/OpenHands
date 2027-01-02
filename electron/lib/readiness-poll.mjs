/**
 * HTTP readiness polling helpers for the Electron main process.
 *
 * Every poll drains the response body so undici's HTTP parser is never left
 * paused on an unread response when the server closes the connection
 * (which otherwise throws an uncaught `AssertionError: assert(!this.paused)`).
 */

/**
 * Wait until `url` responds at all (status < 500).
 */
export async function waitForUrl(
  url,
  timeoutMs = 120_000,
  intervalMs = 600,
  fetchImpl = fetch,
) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetchImpl(url, { signal: AbortSignal.timeout(2000) });
      await res.arrayBuffer().catch(() => {});
      if (res.status < 500) return;
    } catch {}
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(
    `Timed out waiting for ${url} to become ready (${timeoutMs / 1000}s).`,
  );
}

/**
 * Wait until `url` returns HTTP 200 or 401 — meaning the agent-server itself
 * is serving requests, not just that the ingress proxy is up.
 */
export async function waitForAgentServer(
  url = "http://localhost:8000/server_info",
  timeoutMs = 10 * 60_000,
  intervalMs = 1_000,
  fetchImpl = fetch,
) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetchImpl(url, { signal: AbortSignal.timeout(2000) });
      await res.arrayBuffer().catch(() => {});
      if (res.status === 200 || res.status === 401) return;
    } catch {
      // Transient network / DNS / timeout — keep polling until the deadline.
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(
    `Agent server at ${url} never came up (${Math.round(timeoutMs / 1000)}s timeout).`,
  );
}
