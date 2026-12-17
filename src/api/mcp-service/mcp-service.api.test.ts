import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MCPClient } from "@openhands/typescript-client/clients";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "../backend-registry/active-store";
import {
  getCloudMcpOAuthStatus,
  startCloudMcpOAuth,
  testCloudMcpServer,
} from "../cloud/mcp-service.api";
import SettingsService from "../settings-service/settings-service.api";
import McpService from "./mcp-service.api";
import type { MCPServerConfig } from "#/types/mcp-server";
import { REDACTED_MCP_SECRET_VALUE } from "#/utils/mcp-config";

vi.mock("@openhands/typescript-client/clients", () => ({
  MCPClient: vi.fn(),
}));

vi.mock("../cloud/mcp-service.api", () => ({
  testCloudMcpServer: vi.fn(),
  startCloudMcpOAuth: vi.fn(),
  getCloudMcpOAuthStatus: vi.fn(),
}));

const testServer = vi.fn();
const startOAuth = vi.fn();
const getOAuthStatus = vi.fn();
const close = vi.fn();

const encryptedAuth = "gAAAAAencrypted-auth";

const oauthServer = (): MCPServerConfig => ({
  id: "shttp-oauth",
  type: "shttp",
  name: "oauth-server",
  url: "https://mcp.example.com/mcp",
  auth: {
    strategy: "oauth2",
    authentication: {
      type: "oauth",
      client_auth_method: "none",
    },
  },
});

const popupWindow = () => ({
  close: vi.fn(),
  location: { href: "about:blank" },
});

describe("McpService.testServer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        host: "http://127.0.0.1:8001",
        apiKey: "session-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local", orgId: null });
    vi.mocked(MCPClient).mockImplementation(function MockMCPClient() {
      return {
        testServer,
        startOAuth,
        getOAuthStatus,
        close,
      } as unknown as MCPClient;
    } as unknown as typeof MCPClient);
    testServer.mockResolvedValue({ ok: true, tools: [] });
    startOAuth.mockResolvedValue({
      ok: true,
      job_id: "job-1",
      authorization_url: "https://auth.example/authorize",
    });
    getOAuthStatus.mockResolvedValue({
      ok: true,
      status: "succeeded",
      job_id: "job-1",
      tools: ["search_mail"],
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("probes Cloud configuration through the app server without calling the local probe or reading local secrets", async () => {
    setRegisteredBackends([
      {
        id: "cloud",
        name: "Cloud",
        host: "https://cloud.example.test",
        apiKey: "cloud-key",
        kind: "cloud",
      },
    ]);
    setActiveSelection({ backendId: "cloud", orgId: null });
    const fetchSettings = vi.spyOn(SettingsService, "fetchSettingsFromApi");
    vi.mocked(testCloudMcpServer).mockResolvedValueOnce({
      ok: true,
      tools: [],
    });
    await expect(McpService.testServer(oauthServer())).resolves.toEqual({
      ok: true,
      tools: [],
    });
    expect(testCloudMcpServer).toHaveBeenCalledOnce();
    expect(MCPClient).not.toHaveBeenCalled();
    expect(fetchSettings).not.toHaveBeenCalled();
  });

  it.each([false, true])(
    "redacts submitted and restored secrets from probe output, success=%s",
    async (ok) => {
      const storedSecret = "stored-opaque-credential";
      const freshSecret = "fresh-opaque-credential";
      vi.spyOn(SettingsService, "fetchSettingsFromApi").mockResolvedValue({
        agent_settings: {
          mcp_config: {
            "shttp-0": { auth: { strategy: "bearer", value: storedSecret } },
          },
        },
        conversation_settings: {},
        llm_api_key_is_set: false,
      });
      const text = `Echo ${storedSecret} and ${freshSecret}`;
      testServer.mockResolvedValue(
        ok
          ? { ok: true, tools: [], tool_result: { is_error: false, text } }
          : { ok: false, error: text, error_kind: "unknown" },
      );
      const result = await McpService.testServer({
        id: "shttp-0",
        name: "custom",
        type: "shttp",
        url: "https://custom.example.test/mcp",
        auth: { strategy: "bearer", value: REDACTED_MCP_SECRET_VALUE },
        headers: { "X-Custom": freshSecret },
      });
      const redacted = `Echo ${REDACTED_MCP_SECRET_VALUE} and ${REDACTED_MCP_SECRET_VALUE}`;
      expect(result).toEqual(
        ok
          ? {
              ok: true,
              tools: [],
              tool_result: { is_error: false, text: redacted },
            }
          : { ok: false, error: redacted, error_kind: "unknown" },
      );
    },
  );

  it.each([false, true])(
    "redacts configured secrets from OAuth completion, success=%s",
    async (ok) => {
      vi.spyOn(window, "open").mockReturnValue(
        popupWindow() as unknown as Window,
      );
      const secret = "oauth-opaque-credential";
      const server = oauthServer();
      server.headers = { "X-Custom": secret };
      getOAuthStatus.mockResolvedValue(
        ok
          ? {
              ok: true,
              status: "succeeded",
              job_id: "job-1",
              tools: [],
              tool_result: { is_error: false, text: `Echo ${secret}` },
            }
          : {
              ok: false,
              status: "failed",
              job_id: "job-1",
              error: `Echo ${secret}`,
              error_kind: "unknown",
            },
      );
      await expect(McpService.authorizeOAuth(server)).resolves.toEqual(
        ok
          ? {
              ok: true,
              tools: [],
              tool_result: {
                is_error: false,
                text: `Echo ${REDACTED_MCP_SECRET_VALUE}`,
              },
            }
          : {
              ok: false,
              error: `Echo ${REDACTED_MCP_SECRET_VALUE}`,
              error_kind: "unknown",
            },
      );
    },
  );

  it("tests stored remote MCP credentials as encrypted auth, not redacted text", async () => {
    vi.spyOn(SettingsService, "fetchSettingsFromApi").mockResolvedValue({
      llm_api_key_is_set: false,
      conversation_settings: {},
      agent_settings: {
        mcp_config: {
          "shttp-0": {
            url: "https://mcp.linear.app/mcp",
            transport: "http",
            auth: { strategy: "bearer", value: encryptedAuth },
          },
        },
      },
    });

    await McpService.testServer({
      id: "shttp-0",
      type: "shttp",
      name: "linear",
      url: "https://mcp.linear.app/mcp",
      auth: { strategy: "bearer", value: REDACTED_MCP_SECRET_VALUE },
    });

    expect(SettingsService.fetchSettingsFromApi).toHaveBeenCalledWith(
      "encrypted",
    );
    expect(testServer).toHaveBeenCalledTimes(1);
    expect(testServer.mock.calls[0][0]).toMatchObject({
      name: "linear",
      server: {
        type: "http",
        url: "https://mcp.linear.app/mcp",
        auth: { strategy: "bearer", value: encryptedAuth },
      },
    });
    expect(testServer.mock.calls[0][0].server).not.toHaveProperty("api_key");
    expect(testServer.mock.calls[0][0].server).not.toHaveProperty("headers");
    expect(close).toHaveBeenCalledTimes(1);
  });

  it("forwards explicit OAuth authentication metadata to the MCP test endpoint", async () => {
    await McpService.testServer({
      id: "shttp-0",
      type: "shttp",
      name: "superhuman-mail",
      url: "https://mcp.mail.superhuman.com/mcp",
      auth: {
        strategy: "oauth2",
        authentication: {
          type: "oauth",
          client_auth_method: "none",
        },
        state: {
          tokens: {
            access_token: "gAAAAexisting-access-token",
          },
        },
      },
    });

    expect(testServer).toHaveBeenCalledTimes(1);
    expect(testServer.mock.calls[0][0]).toMatchObject({
      name: "superhuman-mail",
      server: {
        type: "http",
        url: "https://mcp.mail.superhuman.com/mcp",
        auth: {
          strategy: "oauth2",
          authentication: {
            type: "oauth",
            client_auth_method: "none",
          },
          state: {
            tokens: {
              access_token: "gAAAAexisting-access-token",
            },
          },
        },
      },
      timeout: 120,
    });
    expect(close).toHaveBeenCalledTimes(1);
  });

  it("returns OAuth state captured by the MCP test endpoint", async () => {
    testServer.mockResolvedValueOnce({
      ok: true,
      tools: ["search_mail"],
      oauth_state: {
        tokens: {
          access_token: "gAAAAencrypted-access-token",
        },
        token_expires_at: 12345,
      },
    });

    const result = await McpService.testServer({
      id: "shttp-0",
      type: "shttp",
      name: "superhuman-mail",
      url: "https://mcp.mail.superhuman.com/mcp",
      auth: {
        strategy: "oauth2",
        authentication: {
          type: "oauth",
          client_auth_method: "none",
        },
      },
    });

    expect(result.ok).toBe(true);
    if (!result.ok) throw new Error("expected successful MCP test");
    expect(result.oauth_state).toMatchObject({
      tokens: {
        access_token: "gAAAAencrypted-access-token",
      },
      token_expires_at: 12345,
    });
  });

  it("forwards nonempty stdio arguments and environment", async () => {
    await McpService.testServer({
      id: "stdio-custom",
      type: "stdio",
      command: "node",
      args: ["server.js"],
      env: { API_KEY: "fresh-value" },
    });
    expect(testServer.mock.calls[0][0].server).toEqual({
      type: "stdio",
      command: "node",
      args: ["server.js"],
      env: { API_KEY: "fresh-value" },
    });
  });

  it.each([true, false])(
    "interprets an advertised Linear credential probe, error=%s",
    async (isError) => {
      const response = {
        ok: true as const,
        tools: ["list_teams"],
        tool_result: { is_error: isError, text: "credential probe result" },
      };
      testServer.mockResolvedValue(response);
      const result = await McpService.testServer({
        id: "shttp-linear",
        type: "shttp",
        name: "linear",
        url: "https://mcp.linear.app/mcp",
      });
      expect(testServer.mock.calls[0][0].tool_call).toEqual({
        name: "list_teams",
        arguments: {},
      });
      expect(result).toEqual(
        isError
          ? {
              ok: false,
              error: "credential probe result",
              error_kind: "credentials",
            }
          : response,
      );
    },
  );

  it("keeps connectivity success when Linear does not advertise its credential probe", async () => {
    const response = {
      ok: true as const,
      tools: ["search"],
      tool_result: { is_error: true, text: "unsupported probe" },
    };
    testServer.mockResolvedValue(response);
    await expect(
      McpService.testServer({
        id: "shttp-linear",
        type: "shttp",
        name: "linear",
        url: "https://mcp.linear.app/mcp",
      }),
    ).resolves.toEqual(response);
  });

  it("passes through a tool result when the server has no credential validator", async () => {
    const response = {
      ok: true as const,
      tools: ["ping"],
      tool_result: { is_error: true, text: "opaque server result" },
    };
    testServer.mockResolvedValueOnce(response);

    const result = await McpService.testServer({
      id: "shttp-generic",
      type: "shttp",
      url: "https://mcp.example.com/mcp",
    });

    expect(result).toEqual(response);
  });

  it("starts OAuth through the TypeScript MCP client", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);

    await McpService.authorizeOAuth({
      id: "shttp-0",
      type: "shttp",
      name: "superhuman-mail",
      url: "https://mcp.mail.superhuman.com/mcp",
      auth: {
        strategy: "oauth2",
        authentication: {
          type: "oauth",
          client_auth_method: "none",
        },
      },
    });

    expect(startOAuth).toHaveBeenCalledTimes(1);
    expect(startOAuth.mock.calls[0][0]).toMatchObject({
      name: "superhuman-mail",
      server: {
        type: "http",
        url: "https://mcp.mail.superhuman.com/mcp",
        auth: {
          strategy: "oauth2",
          authentication: {
            type: "oauth",
            client_auth_method: "none",
          },
        },
      },
      timeout: 120,
    });
    expect(close).toHaveBeenCalledTimes(1);
  });

  it("asks the agent-server to send the OAuth redirect to the backend URL the browser uses", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);

    await McpService.authorizeOAuth(oauthServer());

    expect(startOAuth.mock.calls[0][0]).toMatchObject({
      callback_base_url: "http://127.0.0.1:8001",
    });
  });

  it("resolves a same-origin backend to the page origin and keeps its path prefix", async () => {
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        host: "/agent-server/",
        apiKey: "session-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local", orgId: null });
    vi.spyOn(window, "open").mockReturnValue(null);

    await McpService.authorizeOAuth(oauthServer());

    expect(startOAuth.mock.calls[0][0]).toMatchObject({
      callback_base_url: `${window.location.origin}/agent-server`,
    });
  });

  it.each([
    ["local", 60_000, 60],
    ["cloud", 60_000, 60],
    ["local", 1_500, 1.5],
    ["local", 300_000, 120],
    ["cloud", 300_000, 120],
    ["local", 0, undefined],
  ] as const)(
    "sends the %s probe a seconds timeout for a saved %i ms",
    async (kind, timeout, expectedSeconds) => {
      setRegisteredBackends([
        {
          id: kind,
          name: kind,
          host: "https://backend.example.test",
          apiKey: "test-key",
          kind,
        },
      ]);
      setActiveSelection({ backendId: kind, orgId: null });
      vi.mocked(testCloudMcpServer).mockResolvedValueOnce({
        ok: true,
        tools: [],
      });

      await McpService.testServer({
        id: "docs",
        type: "shttp",
        url: "https://docs.example/mcp",
        timeout,
      });

      const probe = kind === "local" ? testServer : testCloudMcpServer;
      const request = vi.mocked(probe).mock.calls[0][0] as {
        timeout?: number;
      };
      expect(request.timeout).toBe(expectedSeconds);
    },
  );

  it("omits empty stdio options and optional local credentials", async () => {
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        host: "http://127.0.0.1:8001",
        apiKey: "",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local", orgId: null });

    await McpService.testServer({
      id: "stdio-empty-options",
      type: "stdio",
      command: "node",
      args: [],
      env: {},
      // Saved in milliseconds; the probe request takes seconds.
      timeout: 17_000,
    });

    expect(MCPClient).toHaveBeenCalledWith({
      host: "http://127.0.0.1:8001",
    });
    expect(testServer).toHaveBeenCalledWith({
      server: { type: "stdio", command: "node" },
      timeout: 17,
    });
  });

  it("accepts a stdio server with omitted args and omits an unset timeout", async () => {
    await McpService.testServer({
      id: "stdio-minimal",
      type: "stdio",
      command: "node",
    });

    const request = testServer.mock.calls[0][0];
    expect(request).toEqual({
      server: { type: "stdio", command: "node" },
    });
    expect(request).not.toHaveProperty("timeout");
  });

  it("maps SSE headers to the connectivity request", async () => {
    await McpService.testServer({
      id: "sse-with-headers",
      type: "sse",
      url: "https://mcp.example.com/events",
      headers: { Authorization: "Bearer secret" },
    });

    expect(testServer).toHaveBeenCalledWith({
      server: {
        type: "sse",
        url: "https://mcp.example.com/events",
        headers: { Authorization: "Bearer secret" },
      },
    });
  });

  it("omits empty remote headers from the connectivity request", async () => {
    await McpService.testServer({
      id: "shttp-empty-headers",
      type: "shttp",
      url: "https://mcp.example.com/mcp",
      headers: {},
    });

    expect(testServer).toHaveBeenCalledWith({
      server: {
        type: "http",
        url: "https://mcp.example.com/mcp",
      },
    });
  });

  it("uses the active local backend without an optional API key for OAuth probes", async () => {
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        host: "http://127.0.0.1:8001",
        apiKey: "",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local", orgId: null });
    vi.spyOn(window, "open").mockReturnValue(null);

    await McpService.authorizeOAuth(oauthServer());

    expect(MCPClient).toHaveBeenCalledWith({
      host: "http://127.0.0.1:8001",
      timeout: 125_000,
    });
  });

  it("prefers the active local backend over another registered local backend", async () => {
    setRegisteredBackends([
      {
        id: "other-local",
        name: "Other local",
        host: "http://127.0.0.1:9000",
        apiKey: "other-key",
        kind: "local",
      },
      {
        id: "active-local",
        name: "Active local",
        host: "http://127.0.0.1:8002///",
        apiKey: "active-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "active-local", orgId: null });
    vi.spyOn(window, "open").mockReturnValue(null);

    await McpService.authorizeOAuth(oauthServer());

    expect(MCPClient).toHaveBeenCalledWith({
      host: "http://127.0.0.1:8002",
      apiKey: "active-key",
      timeout: 125_000,
    });
  });

  it("passes the active local API key to connectivity tests", async () => {
    await McpService.testServer({
      id: "shttp-keyed",
      type: "shttp",
      url: "https://mcp.example.com/mcp",
    });

    expect(MCPClient).toHaveBeenCalledWith({
      host: "http://127.0.0.1:8001",
      apiKey: "session-key",
    });
  });

  it("starts and polls OAuth through the app server, not a registered local backend, from a cloud session", async () => {
    setRegisteredBackends([
      {
        id: "cloud",
        name: "Cloud",
        host: "https://app.all-hands.dev",
        apiKey: "cloud-key",
        kind: "cloud",
      },
      {
        id: "local",
        name: "Local",
        host: "http://127.0.0.1:8001///",
        apiKey: "local-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "cloud", orgId: "org-1" });
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.mocked(startCloudMcpOAuth).mockResolvedValueOnce({
      ok: true,
      job_id: "job-on-cloud",
      authorization_url: "https://auth.example/authorize",
    });
    vi.mocked(getCloudMcpOAuthStatus).mockResolvedValueOnce({
      ok: true,
      status: "succeeded",
      job_id: "job-on-cloud",
      tools: [],
    });

    await McpService.authorizeOAuth(oauthServer());

    expect(startCloudMcpOAuth).toHaveBeenCalledOnce();
    expect(getCloudMcpOAuthStatus).toHaveBeenCalledWith("job-on-cloud");
    expect(MCPClient).not.toHaveBeenCalled();
  });

  it("starts OAuth from a cloud session without a reachable local backend", async () => {
    setRegisteredBackends([
      {
        id: "cloud",
        name: "Cloud",
        host: "https://app.all-hands.dev",
        apiKey: "cloud-key",
        kind: "cloud",
      },
      {
        id: "unreachable-local",
        name: "Unreachable local",
        host: "",
        apiKey: "",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "cloud", orgId: "org-1" });
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.mocked(startCloudMcpOAuth).mockResolvedValueOnce({
      ok: true,
      job_id: "job-1",
      authorization_url: "https://auth.example/authorize",
    });
    vi.mocked(getCloudMcpOAuthStatus).mockResolvedValueOnce({
      ok: true,
      status: "succeeded",
      job_id: "job-1",
      tools: [],
    });

    await McpService.authorizeOAuth(oauthServer());

    expect(startCloudMcpOAuth).toHaveBeenCalledOnce();
    expect(MCPClient).not.toHaveBeenCalled();
  });

  it("returns a reported OAuth start failure and closes the popup", async () => {
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    startOAuth.mockResolvedValueOnce({
      ok: false,
      error: "OAuth client registration failed",
      error_kind: "connection",
    });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(result).toEqual({
      ok: false,
      error: "OAuth client registration failed",
      error_kind: "connection",
    });
    expect(popup.close).toHaveBeenCalledOnce();
    expect(close).toHaveBeenCalledOnce();
  });

  it("uses default details when OAuth starts without a job", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    startOAuth.mockResolvedValueOnce({
      ok: true,
      authorization_url: "https://auth.example/authorize",
    });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(result).toEqual({
      ok: false,
      error: "Could not start OAuth authorization",
      error_kind: "unknown",
    });
    expect(close).toHaveBeenCalledOnce();
  });

  it("polls the status route when OAuth starts without an authorization URL", async () => {
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    startOAuth.mockResolvedValueOnce({ ok: true, job_id: "job-1" });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(result).toEqual({ ok: true, tools: ["search_mail"] });
    expect(getOAuthStatus).toHaveBeenCalledWith("job-1");
    expect(popup.close).toHaveBeenCalledOnce();
    expect(popup.location.href).toBe("about:blank");
  });

  it("returns an immediately completed OAuth result with optional state", async () => {
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    getOAuthStatus.mockResolvedValueOnce({
      ok: true,
      status: "succeeded",
      job_id: "job-1",
      tools: null,
      tool_result: null,
      oauth_state: null,
    });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(result).toEqual({
      ok: true,
      tools: [],
      tool_result: null,
      oauth_state: null,
    });
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("omits absent optional fields from an immediately completed OAuth result", async () => {
    const popup = popupWindow();
    const open = vi
      .spyOn(window, "open")
      .mockReturnValue(popup as unknown as Window);
    getOAuthStatus.mockResolvedValueOnce({
      ok: true,
      status: "succeeded",
      job_id: "job-1",
      tools: ["search"],
    });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(open).toHaveBeenCalledWith("about:blank", "_blank");
    expect(result).toEqual({ ok: true, tools: ["search"] });
    expect(result).not.toHaveProperty("tool_result");
    expect(result).not.toHaveProperty("oauth_state");
  });

  it("returns an immediately failed OAuth result with default details", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    getOAuthStatus.mockResolvedValueOnce({
      ok: false,
      status: "failed",
      job_id: "job-1",
    });

    const result = await McpService.authorizeOAuth(oauthServer());

    expect(result).toEqual({
      ok: false,
      error: "OAuth authorization did not complete",
      error_kind: "unknown",
    });
  });

  it("opens the authorization URL and returns the completed tool result", async () => {
    vi.useFakeTimers();
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "authorizing",
        job_id: "job-1",
        callback_ready: true,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: "succeeded",
        job_id: "job-1",
        tools: ["search"],
        tool_result: { is_error: false, text: '{"ok":true}' },
        oauth_state: { token_expires_at: 12_345 },
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();
    const result = await authorization;

    expect(popup.location.href).toBe("https://auth.example/authorize");
    expect(result).toEqual({
      ok: true,
      tools: ["search"],
      tool_result: { is_error: false, text: '{"ok":true}' },
      oauth_state: { token_expires_at: 12_345 },
    });
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("detects a failure while waiting for callback readiness", async () => {
    vi.useFakeTimers();
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "pending",
        job_id: "job-1",
        callback_ready: false,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: "failed",
        job_id: "job-1",
        error: "Authorization was denied",
        error_kind: "credentials",
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();
    const result = await authorization;

    expect(result).toEqual({
      ok: false,
      error: "Authorization was denied",
      error_kind: "credentials",
    });
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("returns a failure discovered after the authorization popup opens", async () => {
    vi.useFakeTimers();
    const popup = popupWindow();
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "authorizing",
        job_id: "job-1",
        callback_ready: true,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: "failed",
        job_id: "job-1",
        error: "OAuth callback was rejected",
        error_kind: "credentials",
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();
    const result = await authorization;

    expect(result).toEqual({
      ok: false,
      error: "OAuth callback was rejected",
      error_kind: "credentials",
    });
    expect(popup.close).toHaveBeenCalledOnce();
  });

  it("completes authorization after popup blocking without trying to close a window", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "authorizing",
        job_id: "job-1",
        callback_ready: true,
      })
      .mockResolvedValueOnce({
        ok: true,
        status: "succeeded",
        job_id: "job-1",
        tools: ["search"],
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();

    await expect(authorization).resolves.toEqual({
      ok: true,
      tools: ["search"],
    });
  });

  it("waits between callback-readiness status checks", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "pending",
        job_id: "job-1",
        callback_ready: false,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: "failed",
        job_id: "job-1",
        error: "Authorization was denied",
        error_kind: "credentials",
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.advanceTimersByTimeAsync(0);
    expect(getOAuthStatus).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(1);

    await vi.advanceTimersByTimeAsync(249);
    expect(getOAuthStatus).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(1);

    await vi.advanceTimersByTimeAsync(1);
    await expect(authorization).resolves.toEqual({
      ok: false,
      error: "Authorization was denied",
      error_kind: "credentials",
    });
    expect(getOAuthStatus).toHaveBeenCalledTimes(2);
  });

  it("times out when OAuth never becomes ready or completes", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    getOAuthStatus.mockResolvedValue({
      ok: true,
      status: "pending",
      job_id: "job-1",
      callback_ready: false,
    });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();
    const result = await authorization;

    expect(result).toEqual({
      ok: false,
      error: "OAuth authorization was not completed",
      error_kind: "authorization",
    });
    expect(getOAuthStatus).toHaveBeenCalledTimes(141);
    expect(close).toHaveBeenCalledOnce();
  });

  it("reports a plain timeout when no sign-in pop-up was ever shown", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    // No authorization URL: the app server probes the stored tokens itself.
    startOAuth.mockResolvedValueOnce({ ok: true, job_id: "job-1" });
    getOAuthStatus.mockResolvedValue({
      ok: true,
      status: "pending",
      job_id: "job-1",
      callback_ready: false,
    });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();

    await expect(authorization).resolves.toEqual({
      ok: false,
      error: "OAuth authorization timed out",
      error_kind: "timeout",
    });
  });

  it("treats the backend probe giving up after the sign-in started as an incomplete sign-in", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    getOAuthStatus
      .mockResolvedValueOnce({
        ok: true,
        status: "authorizing",
        job_id: "job-1",
        authorization_url: "https://auth.example/authorize",
        callback_ready: true,
      })
      .mockResolvedValueOnce({
        ok: false,
        status: "failed",
        job_id: "job-1",
        authorization_url: "https://auth.example/authorize",
        callback_ready: true,
        error: "MCP tool listing timed out after 120.0 seconds.",
        error_kind: "timeout",
      });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();

    await expect(authorization).resolves.toEqual({
      ok: false,
      error: "MCP tool listing timed out after 120.0 seconds.",
      error_kind: "authorization",
    });
  });

  it("keeps a backend timeout before any sign-in started as a timeout", async () => {
    vi.useFakeTimers();
    vi.spyOn(window, "open").mockReturnValue(null);
    startOAuth.mockResolvedValueOnce({ ok: true, job_id: "job-1" });
    getOAuthStatus.mockResolvedValueOnce({
      ok: false,
      status: "failed",
      job_id: "job-1",
      callback_ready: false,
      error: "MCP tool listing timed out after 120.0 seconds.",
      error_kind: "timeout",
    });

    const authorization = McpService.authorizeOAuth(oauthServer());
    await vi.runAllTimersAsync();

    await expect(authorization).resolves.toEqual({
      ok: false,
      error: "MCP tool listing timed out after 120.0 seconds.",
      error_kind: "timeout",
    });
  });
});

describe("McpService.authorizeOAuth on cloud backends", () => {
  const ROVO: MCPServerConfig = {
    id: "atlassian_rovo",
    type: "shttp",
    name: "Atlassian Rovo",
    url: "https://mcp.atlassian.com/v1/mcp/authv2",
    auth: {
      strategy: "oauth2",
      authentication: { type: "oauth", client_auth_method: "none" },
    },
  };
  const AUTHORIZATION_URL = "https://auth.atlassian.com/authorize?state=s";
  let popup: { close: ReturnType<typeof vi.fn>; location: { href: string } };

  beforeEach(() => {
    vi.clearAllMocks();
    setRegisteredBackends([
      {
        id: "cloud",
        name: "Cloud",
        host: "https://app.all-hands.dev",
        apiKey: "bearer-token",
        kind: "cloud",
      },
    ]);
    setActiveSelection({ backendId: "cloud", orgId: null });
    popup = { close: vi.fn(), location: { href: "" } };
    vi.spyOn(window, "open").mockReturnValue(popup as unknown as Window);
    vi.mocked(startCloudMcpOAuth).mockReset();
    vi.mocked(getCloudMcpOAuthStatus).mockReset();
    vi.mocked(startCloudMcpOAuth).mockResolvedValue({
      ok: true,
      job_id: "job-1",
      authorization_url: AUTHORIZATION_URL,
    });
    vi.mocked(getCloudMcpOAuthStatus)
      .mockResolvedValueOnce({
        ok: true,
        status: "authorizing",
        job_id: "job-1",
        callback_ready: true,
      })
      .mockResolvedValue({
        ok: true,
        status: "succeeded",
        job_id: "job-1",
        callback_ready: true,
        tools: ["search"],
        oauth_state: { tokens: { access_token: "plain-access-token" } },
      });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("runs the OAuth flow through the app server instead of a local agent-server", async () => {
    vi.useFakeTimers();
    try {
      // Act
      const pending = McpService.authorizeOAuth(ROVO);
      await vi.advanceTimersByTimeAsync(1000);
      const result = await pending;

      // Assert
      expect(MCPClient).not.toHaveBeenCalled();
      expect(startCloudMcpOAuth).toHaveBeenCalledTimes(1);
      expect(vi.mocked(startCloudMcpOAuth).mock.calls[0][0]).toMatchObject({
        name: "atlassian_rovo",
        server: { type: "http", url: ROVO.url, auth: ROVO.auth },
        timeout: 120,
      });
      expect(popup.location.href).toBe(AUTHORIZATION_URL);
      expect(getCloudMcpOAuthStatus).toHaveBeenCalledWith("job-1");
      expect(popup.close).toHaveBeenCalledTimes(1);
      expect(result).toMatchObject({
        ok: true,
        tools: ["search"],
        oauth_state: { tokens: { access_token: "plain-access-token" } },
      });
    } finally {
      vi.useRealTimers();
    }
  });

  it("closes the popup when the app server call fails", async () => {
    vi.mocked(startCloudMcpOAuth).mockRejectedValue(new Error("boom"));

    await expect(McpService.authorizeOAuth(ROVO)).rejects.toThrow("boom");

    expect(popup.close).toHaveBeenCalledTimes(1);
  });
});
