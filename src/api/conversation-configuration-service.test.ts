import type { SecretObject } from "@openhands/typescript-client";
import {
  AgentServerClient,
  ConversationClient,
} from "@openhands/typescript-client/clients";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getActiveBackend } from "./backend-registry/active-store";
import { callCloudProxy } from "./cloud/proxy";
import {
  addConversationMcpServers,
  addConversationSecretRefs,
  updateConversationSecrets,
} from "./conversation-configuration-service";

const mocks = vi.hoisted(() => ({
  backend: {
    id: "local-backend",
    kind: "local" as "local" | "cloud",
    host: "http://localhost:3000",
    apiKey: "local-key",
  },
  post: vi.fn(),
  close: vi.fn(),
  updateSecrets: vi.fn(),
}));

vi.mock("./backend-registry/active-store", () => ({
  getActiveBackend: vi.fn(() => ({ backend: mocks.backend, orgId: null })),
  getEffectiveLocalBackend: vi.fn(() =>
    mocks.backend.kind === "local" ? mocks.backend : null,
  ),
}));

vi.mock("./cloud/proxy", () => ({
  callCloudProxy: vi.fn(),
}));

vi.mock("@openhands/typescript-client/clients", () => ({
  AgentServerClient: vi.fn(function AgentServerClient() {
    return {
      post: mocks.post,
      close: mocks.close,
    };
  }),
  ConversationClient: vi.fn(function ConversationClient() {
    return {
      updateSecrets: mocks.updateSecrets,
    };
  }),
}));

describe("conversation-configuration-service", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.backend = {
      id: "local-backend",
      kind: "local",
      host: "http://localhost:3000",
      apiKey: "local-key",
    };
    mocks.post.mockResolvedValue({ success: true });
    mocks.updateSecrets.mockResolvedValue({ success: true });
    vi.mocked(callCloudProxy).mockResolvedValue({ success: true });
  });

  it("updates conversation secrets through the local typed client", async () => {
    const secret: SecretObject = {
      kind: "StaticSecret",
      value: "secret-value",
    };

    await updateConversationSecrets("conversation/1", {
      secrets: { MY_TOKEN: secret },
    });

    expect(getActiveBackend).toHaveBeenCalled();
    expect(ConversationClient).toHaveBeenCalledOnce();
    expect(mocks.updateSecrets).toHaveBeenCalledWith("conversation/1", {
      secrets: { MY_TOKEN: secret },
    });
    expect(callCloudProxy).not.toHaveBeenCalled();
  });

  it("posts conversation MCP servers directly to the local agent server", async () => {
    await addConversationMcpServers("conversation-1", {
      mcp_servers: {
        fetch: { transport: "stdio", command: "python3" },
      },
    });

    expect(AgentServerClient).toHaveBeenCalledOnce();
    expect(mocks.post).toHaveBeenCalledWith(
      "/api/conversations/conversation-1/mcp",
      {
        mcp_servers: {
          fetch: { transport: "stdio", command: "python3" },
        },
      },
    );
    expect(mocks.close).toHaveBeenCalledOnce();
    expect(callCloudProxy).not.toHaveBeenCalled();
  });

  it("routes conversation secrets through the cloud app-conversation API", async () => {
    mocks.backend = {
      id: "cloud-backend",
      kind: "cloud",
      host: "https://cloud.example.test",
      apiKey: "cloud-key",
    };
    const secret: SecretObject = {
      kind: "StaticSecret",
      value: "inline-value",
    };

    await updateConversationSecrets("conversation/1", {
      secrets: { INLINE_SECRET: secret },
      secret_names: ["SAVED_SECRET"],
    });

    expect(callCloudProxy).toHaveBeenCalledWith({
      backend: mocks.backend,
      method: "POST",
      path: "/api/v1/app-conversations/conversation%2F1/secrets",
      body: {
        secrets: { INLINE_SECRET: secret },
        secret_names: ["SAVED_SECRET"],
      },
    });
    expect(ConversationClient).not.toHaveBeenCalled();
  });

  it("routes saved secret references through cloud as names", async () => {
    mocks.backend = {
      id: "cloud-backend",
      kind: "cloud",
      host: "https://cloud.example.test",
      apiKey: "cloud-key",
    };

    await addConversationSecretRefs("conversation/1", [
      { name: "SAVED_SECRET", description: "saved token" },
    ]);

    expect(callCloudProxy).toHaveBeenCalledWith({
      backend: mocks.backend,
      method: "POST",
      path: "/api/v1/app-conversations/conversation%2F1/secrets",
      body: { secret_names: ["SAVED_SECRET"] },
    });
    expect(ConversationClient).not.toHaveBeenCalled();
  });

  it("routes conversation MCP references and inline servers through cloud", async () => {
    mocks.backend = {
      id: "cloud-backend",
      kind: "cloud",
      host: "https://cloud.example.test",
      apiKey: "cloud-key",
    };

    await addConversationMcpServers("conversation-1", {
      mcp_server_names: ["saved-linear"],
      mcp_servers: {
        inline: {
          transport: "streamable-http",
          url: "https://inline.example.test/mcp",
        },
      },
    });

    expect(callCloudProxy).toHaveBeenCalledWith({
      backend: mocks.backend,
      method: "POST",
      path: "/api/v1/app-conversations/conversation-1/mcp",
      body: {
        mcp_server_names: ["saved-linear"],
        mcp_servers: {
          inline: {
            transport: "streamable-http",
            url: "https://inline.example.test/mcp",
          },
        },
      },
    });
    expect(AgentServerClient).not.toHaveBeenCalled();
  });
});
