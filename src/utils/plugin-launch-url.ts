import type { PluginSpec } from "#/api/conversation-service/agent-server-conversation-service.types";

/**
 * Build the in-app path to the `/launch` screen for the given plugins, so the
 * Plugins UI can start a conversation with a plugin by reusing the existing
 * launch flow. Inverse of `parsePluginsFromUrl` in `src/routes/launch.tsx` —
 * keep the base64-encoded JSON `plugins` format in sync with that decoder.
 *
 * The base64 payload can contain `+`, `/`, and `=`; encoding it through
 * `URLSearchParams` percent-escapes those so `/launch` reads back the exact
 * string (a raw `+` would otherwise be decoded as a space and break `atob`).
 */
export function buildPluginLaunchPath(plugins: PluginSpec[]): string {
  // Escape non-ASCII UTF-16 code units so existing launch decoders can keep
  // treating the base64 payload as JSON, including for older Latin-1 links.
  const json = JSON.stringify(plugins).replace(
    /[\u0080-\uffff]/g,
    (unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );
  const encoded = btoa(json);
  const params = new URLSearchParams({ plugins: encoded });
  return `/launch?${params.toString()}`;
}
