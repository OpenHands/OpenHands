import { extractModelAndProvider } from "./extract-model-and-provider";

/**
 * Base URLs a hosted provider is known to use by default. A profile (or
 * provider connection) whose `base_url` is one of these is still talking to the
 * hosted provider; anything else is a custom (often self-hosted) endpoint.
 *
 * Extracted from the LLM settings screen so the composer can identify where a
 * profile's model is actually served from using the exact rule Settings uses to
 * decide that a profile carries a custom Base URL.
 */
export const KNOWN_PROVIDER_DEFAULT_BASE_URLS: Partial<
  Record<string, Set<string>>
> = {
  openai: new Set(["https://api.openai.com", "https://api.openai.com/v1"]),
  moonshot: new Set(["https://api.kimi.com/coding/v1"]),
};

/** Lowercase, strip a trailing slash, and drop the query/fragment. */
export const normalizeBaseUrl = (baseUrl: string): string => {
  try {
    const parsedUrl = new URL(baseUrl);
    const normalizedPath = parsedUrl.pathname.replace(/\/+$/, "") || "";
    return `${parsedUrl.origin}${normalizedPath}`;
  } catch {
    return baseUrl.trim().replace(/\/+$/, "");
  }
};

/**
 * Whether a `base_url` is the default endpoint of the model's provider (or of
 * any known provider) — i.e. whether it is *not* a custom endpoint.
 */
export const isProviderDefaultBaseUrl = (
  model: string,
  baseUrl: string,
): boolean => {
  const normalizedBaseUrl = normalizeBaseUrl(baseUrl);
  const { provider } = extractModelAndProvider(model);

  if (provider) {
    const knownDefaults = KNOWN_PROVIDER_DEFAULT_BASE_URLS[provider];
    if (knownDefaults) {
      return knownDefaults.has(normalizedBaseUrl);
    }
  }

  return Object.values(KNOWN_PROVIDER_DEFAULT_BASE_URLS).some((knownDefaults) =>
    knownDefaults?.has(normalizedBaseUrl),
  );
};

/**
 * Hostnames that can only resolve to the user's own machine or Docker host —
 * a model served there is a local source, never a hosted provider.
 */
const LOCAL_HOSTNAMES = new Set([
  "localhost",
  "localhost.localdomain",
  "ip6-localhost",
  "ip6-loopback",
  "0.0.0.0",
  "::1",
  "::",
  "host.docker.internal",
  "gateway.docker.internal",
  "kubernetes.docker.internal",
]);

/** Suffixes that mark a machine on the user's own network. */
const LOCAL_HOSTNAME_SUFFIXES = [".localhost", ".local", ".internal", ".lan"];

const PRIVATE_IPV4_RANGES = /^(10\.|127\.|192\.168\.|169\.254\.|0\.)/;

/** Extract the hostname from a `base_url`, tolerating a missing scheme. */
export function getBaseUrlHostname(baseUrl: string): string | null {
  const trimmed = baseUrl.trim();
  if (!trimmed) return null;

  try {
    const { hostname } = new URL(trimmed);
    if (hostname) return hostname.toLowerCase();
    // A scheme-less `ollama:11434` parses as scheme + opaque path: no host.
  } catch {
    // No scheme (`localhost:8000/v1`) — parse the host by hand below.
  }

  const withoutScheme = trimmed.replace(/^[a-z][a-z0-9+.-]*:\/\//i, "");
  const authority = withoutScheme.split("/")[0] ?? "";
  const host = authority.replace(/^\[/, "").replace(/\].*$/, "").split(":")[0];
  return host ? host.toLowerCase() : null;
}

const isPrivateIpv4 = (hostname: string): boolean => {
  if (!/^\d{1,3}(\.\d{1,3}){3}$/.test(hostname)) return false;
  const [first, second] = hostname.split(".").map(Number);
  return (
    PRIVATE_IPV4_RANGES.test(hostname) ||
    (first === 172 && second >= 16 && second <= 31)
  );
};

/**
 * Whether a `base_url` points at a local or self-hosted endpoint: loopback,
 * private/link-local addresses, container-internal names, `.local`/`.internal`
 * names, or a bare machine name with no domain (`http://gpu-box:8000/v1`).
 */
export function isLocalEndpointBaseUrl(
  baseUrl: string | null | undefined,
): boolean {
  if (!baseUrl?.trim()) return false;
  const hostname = getBaseUrlHostname(baseUrl);
  if (!hostname) return false;

  if (LOCAL_HOSTNAMES.has(hostname)) return true;
  if (hostname.startsWith("127.")) return true;
  if (isPrivateIpv4(hostname)) return true;
  if (hostname.startsWith("[") || hostname.includes(":")) {
    // IPv6 loopback / link-local (`fe80::`) / unique-local (`fc00::`, `fd00::`).
    const bare = hostname.replace(/^\[|\]$/g, "");
    if (bare === "::1" || bare === "::") return true;
    if (/^f[cd][0-9a-f]{2}:/i.test(bare)) return true;
    if (/^fe80:/i.test(bare)) return true;
  }
  if (LOCAL_HOSTNAME_SUFFIXES.some((suffix) => hostname.endsWith(suffix))) {
    return true;
  }
  // A bare hostname (`ollama`, `gpu-box`) has no domain, so it is a machine on
  // the user's own network rather than a public provider host.
  return !hostname.includes(".");
}
