import type { MCPConfig, SecretObject } from "@openhands/typescript-client";
import {
  AgentServerClient,
  ConversationClient,
} from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "./agent-server-client-options";
import {
  buildCustomSecrets,
  type CustomSecretInput,
} from "./agent-server-adapter";
import { getActiveBackend } from "./backend-registry/active-store";
import { callCloudProxy } from "./cloud/proxy";

// Temporary mirrors of software-agent-sdk endpoints until its TypeScript client is published.
export interface AddConversationMcpServersRequest {
  mcp_servers?: MCPConfig;
  mcp_server_names?: string[];
}

export interface UpdateConversationSecretsRequest {
  secrets?: Record<string, SecretObject>;
  secret_names?: string[];
}

export interface ConversationConfigurationSuccess {
  success: boolean;
}

export function selectConversationMcpServers(
  mcpConfig: MCPConfig | undefined,
  refs: string[],
): MCPConfig {
  const selected: MCPConfig = {};
  for (const ref of refs) {
    const server = mcpConfig?.[ref];
    if (server) selected[ref] = server;
  }
  return selected;
}

export async function addConversationMcpServers(
  conversationId: string,
  request: AddConversationMcpServersRequest,
): Promise<ConversationConfigurationSuccess> {
  const { backend } = getActiveBackend();
  if (backend.kind === "cloud") {
    return callCloudProxy<ConversationConfigurationSuccess>({
      backend,
      method: "POST",
      path: `/api/v1/app-conversations/${encodeURIComponent(conversationId)}/mcp`,
      body: request,
    });
  }

  const client = new AgentServerClient(getAgentServerClientOptions());
  try {
    return await client.post<ConversationConfigurationSuccess>(
      `/api/conversations/${encodeURIComponent(conversationId)}/mcp`,
      { mcp_servers: request.mcp_servers ?? {} },
    );
  } finally {
    client.close();
  }
}

export async function updateConversationSecrets(
  conversationId: string,
  request: UpdateConversationSecretsRequest,
): Promise<ConversationConfigurationSuccess> {
  const { backend } = getActiveBackend();
  if (backend.kind === "cloud") {
    return callCloudProxy<ConversationConfigurationSuccess>({
      backend,
      method: "POST",
      path: `/api/v1/app-conversations/${encodeURIComponent(conversationId)}/secrets`,
      body: request,
    });
  }

  return new ConversationClient(getAgentServerClientOptions()).updateSecrets(
    conversationId,
    { secrets: request.secrets ?? {} },
  );
}

export async function addConversationSecretRefs(
  conversationId: string,
  secretsToAdd: CustomSecretInput[],
): Promise<ConversationConfigurationSuccess> {
  const { backend } = getActiveBackend();
  if (backend.kind === "cloud") {
    const secretNames = secretsToAdd.map((secret) => secret.name);
    if (secretNames.length === 0) return { success: true };
    return updateConversationSecrets(conversationId, {
      secret_names: secretNames,
    });
  }

  const secrets = buildCustomSecrets(secretsToAdd);
  if (!secrets) return { success: true };
  return updateConversationSecrets(conversationId, { secrets });
}
