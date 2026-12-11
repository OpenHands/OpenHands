import { useQuery } from "@tanstack/react-query";
import { ServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import { callCloudProxy } from "#/api/cloud/proxy";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";
import { CONVERSATION_CONFIGURATION_QUERY_KEYS } from "./query-keys";

const CONFIGURATION_ADDITIONS_CAPABILITY =
  "conversation_configuration_additions_v1";
const MCP_INSTALL_CAPABILITY = "conversation_mcp_install_v1";
const MODEL_ROUTER_ROUTES_CAPABILITY = "conversation_model_router_routes_v1";

interface ConversationRuntimeCapabilityOptions {
  conversationUrl?: string | null;
  sessionApiKey?: string | null;
  sandboxStatus?: string | null;
}

interface ServerInfoWithCapabilities {
  capabilities?: string[] | null;
}

function hasCapability(
  capabilities: string[] | undefined,
  capability: string,
): boolean {
  return capabilities?.includes(capability) === true;
}

/**
 * A disabled query still returns whatever another caller cached under the same
 * key. A local backend keys its capabilities by host, not by conversation, so
 * a caller with no conversation (the Home composer) would otherwise inherit
 * the answer cached while a conversation was open (#20509).
 */
function capabilitiesWhenEnabled(
  enabled: boolean,
  capabilities: string[] | undefined,
): string[] | undefined {
  return enabled ? capabilities : undefined;
}

function useCloudConfigurationCapabilities(enabled: boolean) {
  const { backend } = useActiveBackend();
  // The connection revision changes with host/credentials; keep API keys out of the cache key.
  // eslint-disable-next-line @tanstack/query/exhaustive-deps
  const { data } = useQuery({
    queryKey: CONVERSATION_CONFIGURATION_QUERY_KEYS.cloudCapability(
      backend.id,
      backend.connectionRevision,
    ),
    queryFn: async () => {
      const info = await callCloudProxy<ServerInfoWithCapabilities>({
        backend,
        method: "GET",
        path: "/server_info",
      });
      return info.capabilities ?? [];
    },
    enabled: enabled && backend.kind === "cloud",
    staleTime: 5 * 60 * 1000,
    retry: false,
    meta: { disableToast: true },
  });
  return { data: capabilitiesWhenEnabled(enabled, data) };
}

function useRuntimeConfigurationCapabilities(
  enabled: boolean,
  runtime: ConversationRuntimeCapabilityOptions = {},
) {
  const { backend } = useActiveBackend();
  const runtimeUrl =
    backend.kind === "cloud" ? runtime.conversationUrl : backend.host;
  const apiKey =
    backend.kind === "cloud" ? runtime.sessionApiKey : backend.apiKey;
  const isRuntimeReachable =
    backend.kind === "local" || runtime.sandboxStatus === "RUNNING";
  const shouldQuery = enabled && !!runtimeUrl && isRuntimeReachable;

  // The connection revision/runtime URL change with credentials; keep API keys out of the cache key.
  // eslint-disable-next-line @tanstack/query/exhaustive-deps
  const { data } = useQuery({
    queryKey: CONVERSATION_CONFIGURATION_QUERY_KEYS.runtimeCapability(
      backend.id,
      backend.connectionRevision,
      runtimeUrl ?? null,
    ),
    queryFn: async () => {
      const info = await new ServerClient(
        getAgentServerClientOptions({
          ...(backend.kind === "cloud"
            ? { conversationUrl: runtime.conversationUrl }
            : { host: backend.host }),
          apiKey,
          sessionApiKey: apiKey,
        }),
      ).getServerInfo();
      return info.capabilities ?? [];
    },
    enabled: shouldQuery,
    staleTime: 5 * 60 * 1000,
    retry: false,
    meta: { disableToast: true },
  });
  return { data: capabilitiesWhenEnabled(enabled, data) };
}

export function useConversationConfigurationCapability(
  enabled: boolean,
  runtime?: ConversationRuntimeCapabilityOptions,
) {
  const { backend } = useActiveBackend();
  const { data: runtimeCapabilities } = useRuntimeConfigurationCapabilities(
    enabled,
    runtime,
  );
  const { data: cloudCapabilities } =
    useCloudConfigurationCapabilities(enabled);
  const runtimeSupportsConfiguration = hasCapability(
    runtimeCapabilities,
    CONFIGURATION_ADDITIONS_CAPABILITY,
  );
  return {
    data:
      backend.kind === "cloud"
        ? runtimeSupportsConfiguration &&
          hasCapability(cloudCapabilities, CONFIGURATION_ADDITIONS_CAPABILITY)
        : runtimeSupportsConfiguration,
  };
}

export function useConversationMcpCapabilities(
  enabled: boolean,
  runtime?: ConversationRuntimeCapabilityOptions,
) {
  const { backend } = useActiveBackend();
  const { data: runtimeCapabilities } = useRuntimeConfigurationCapabilities(
    enabled,
    runtime,
  );
  const { data: cloudCapabilities } =
    useCloudConfigurationCapabilities(enabled);
  const runtimeSupportsMcp = hasCapability(
    runtimeCapabilities,
    MCP_INSTALL_CAPABILITY,
  );
  return {
    canInstall:
      backend.kind === "cloud"
        ? runtimeSupportsMcp &&
          hasCapability(cloudCapabilities, MCP_INSTALL_CAPABILITY)
        : runtimeSupportsMcp,
  };
}

export function useConversationLlmCapabilities(
  enabled: boolean,
  runtime?: ConversationRuntimeCapabilityOptions,
) {
  const { backend } = useActiveBackend();
  const { data: runtimeCapabilities } = useRuntimeConfigurationCapabilities(
    enabled,
    runtime,
  );
  const { data: cloudCapabilities } =
    useCloudConfigurationCapabilities(enabled);
  const { data: cloudConfig } = useCloudIntegrationsConfig({
    enabled: enabled && backend.kind === "cloud",
  });
  const runtimeSupportsRouter = hasCapability(
    runtimeCapabilities,
    MODEL_ROUTER_ROUTES_CAPABILITY,
  );
  return {
    canRoute:
      backend.kind === "cloud"
        ? cloudConfig?.isModelRouterEnabled === true &&
          runtimeSupportsRouter &&
          hasCapability(cloudCapabilities, MODEL_ROUTER_ROUTES_CAPABILITY)
        : runtimeSupportsRouter,
  };
}
