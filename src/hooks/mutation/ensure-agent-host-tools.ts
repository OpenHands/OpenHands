import type { QueryClient } from "@tanstack/react-query";

import { agentProfileSupportsTools } from "#/api/agent-profiles-service/profile-field-support";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import { SERVER_CHILD_CONVERSATION_TOOL_NAME } from "#/constants/child-conversation";
import {
  buildProfileToolsValue,
  readProfileTools,
  type ProfileToolSpec,
} from "#/constants/profile-tools";
import { toolCatalogQueryOptions } from "#/hooks/query/use-tool-catalog";
import { updateAgentProfile } from "#/hooks/mutation/sync-agent-profiles";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";

/**
 * Agent-server tools the host attaches instead of the user picking them from
 * the catalog. Canvas launches by agent profile, and a profile launch takes its
 * tool set from the profile, so writing the profile is the only launch-time
 * channel Canvas has for them. The child launcher is registered by the server
 * (`user_selectable: false`, `in_default_set: false`) but stays inert until it
 * is on the agent.
 */
const HOST_TOOL_NAMES: readonly string[] = [
  SERVER_CHILD_CONVERSATION_TOOL_NAME,
];

const toToolsChange = (
  tools: ProfileToolSpec[] | null,
): { tools: ProfileToolSpec[] } | null => (tools ? { tools } : null);

/** Host tools this backend advertises as runnable, in the server's order. */
export function usableHostTools(
  catalog: readonly { name: string; usable: boolean }[],
): string[] {
  const usable = new Set(
    catalog.filter(({ usable: canRun }) => canRun).map(({ name }) => name),
  );
  return HOST_TOOL_NAMES.filter((name) => usable.has(name));
}

/**
 * The profile's `tools` with the host tools added, or `null` when it already
 * has them all. A profile on the standard set stores `null`, which cannot
 * express "the standard set plus one tool", so the standard set is pinned
 * alongside the host tool — the same trade the profile editor makes when a user
 * turns a tool on.
 */
export function withHostTools(
  tools: unknown,
  hostTools: readonly string[],
  standardTools: readonly string[],
): ProfileToolSpec[] | null {
  const stored = readProfileTools(tools);
  const missing = hostTools.filter((name) => !stored.selected.includes(name));
  if (missing.length === 0) return null;
  const base = stored.mode === "standard" ? standardTools : stored.selected;
  return buildProfileToolsValue({
    mode: "custom",
    selected: [...base, ...missing],
    params: stored.params,
  });
}

function isEnvironmentStillActive(expected: ResolvedActiveBackend): boolean {
  try {
    assertActiveEnvironment(expected);
    return true;
  } catch {
    return false;
  }
}

async function attachHostTools(
  queryClient: QueryClient,
  profileName: string,
  environment: ResolvedActiveBackend,
): Promise<{ attached: boolean; retryable: boolean }> {
  const catalog = await queryClient
    .ensureQueryData(toolCatalogQueryOptions(environment.backend))
    .catch(() => undefined);
  if (!catalog) return { attached: false, retryable: true };
  if (!isEnvironmentStillActive(environment)) {
    return { attached: false, retryable: true };
  }
  const hostTools = usableHostTools(catalog);
  if (hostTools.length === 0) return { attached: false, retryable: false };
  const standardTools = catalog
    .filter(({ in_default_set: inDefault, usable }) => inDefault && usable)
    .map(({ name }) => name);
  let failed = false;
  await updateAgentProfile(
    queryClient,
    profileName,
    (stored) => {
      if (!isEnvironmentStillActive(environment)) {
        failed = true;
        return null;
      }
      return stored.agent_kind === "openhands"
        ? toToolsChange(withHostTools(stored.tools, hostTools, standardTools))
        : null;
    },
    {
      // Attaching is best effort: a launch must not fail over it.
      onError: (error: unknown) => {
        failed = true;
        console.warn(
          "Could not attach the host tools to the agent profile:",
          error,
        );
      },
    },
  );
  return { attached: !failed, retryable: failed };
}

/**
 * In-flight or settled attempts per query client, keyed by
 * `backendId:host:connectionRevision:profile`. Retryable failures evict their
 * entry so a later launch can recover.
 */
const profileAttempts = new WeakMap<
  QueryClient,
  Map<string, Promise<boolean>>
>();

/**
 * Resolve once the profile carries the host tools the active backend offers.
 * Concurrent launches share the same in-flight attempt; transient failures
 * evict the entry so subsequent launches retry.
 */
export function ensureAgentHostTools(
  queryClient: QueryClient,
  profileName: string,
): Promise<boolean> {
  if (!agentProfileSupportsTools()) return Promise.resolve(false);
  const environment = getActiveBackend();
  const { backend } = environment;
  const key = `${backend.id}:${backend.host}:${backend.connectionRevision}:${profileName}`;
  let attempts = profileAttempts.get(queryClient);
  if (!attempts) {
    attempts = new Map();
    profileAttempts.set(queryClient, attempts);
  }
  const existing = attempts.get(key);
  if (existing) return existing;

  const attempt = attachHostTools(queryClient, profileName, environment).then(
    ({ attached, retryable }) => {
      if (retryable) attempts.delete(key);
      return attached;
    },
    () => {
      attempts.delete(key);
      return false;
    },
  );
  attempts.set(key, attempt);
  return attempt;
}
