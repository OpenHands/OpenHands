import {
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";
import {
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import EventService from "#/api/event-service/event-service.api";
import i18n, { OPENHANDS_I18N_NAMESPACE } from "#/i18n";
import translations from "#/i18n/translation.json";
import type { CanvasExtensionConversationItem } from "#/types/canvas-extension";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import { createCanvasExtensionConversationHost } from "./canvas-extension-conversation-host";

/** A WebSocket the test drives by hand. */
class FakeWebSocket {
  static CONNECTING = 0;

  static OPEN = 1;

  static CLOSING = 2;

  static CLOSED = 3;

  static instances: FakeWebSocket[] = [];

  readyState = FakeWebSocket.CONNECTING;

  sent: string[] = [];

  onopen: (() => void) | null = null;

  onmessage: ((message: { data: string }) => void) | null = null;

  onclose: (() => void) | null = null;

  constructor(public url: string) {
    FakeWebSocket.instances.push(this);
  }

  send(data: string) {
    this.sent.push(data);
  }

  close() {
    this.readyState = FakeWebSocket.CLOSED;
    this.onclose?.();
  }

  open() {
    this.readyState = FakeWebSocket.OPEN;
    this.onopen?.();
  }

  /** The server dropping the connection. */
  drop() {
    this.close();
  }

  frame(frame: unknown) {
    this.onmessage?.({ data: JSON.stringify(frame) });
  }

  durable(seq: number, event: unknown) {
    this.frame({ type: "durable", seq, event });
  }
}

const localBackend: Backend = {
  id: "local-backend",
  name: "Local",
  host: "http://127.0.0.1:8000",
  apiKey: "local-key",
  kind: "local",
};
const cloudBackend: Backend = {
  id: "cloud-backend",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "cloud-key",
  kind: "cloud",
};

const conversation = {
  id: "conv-1",
  sandbox_id: null,
  sandbox_status: null,
  selected_repository: null,
  execution_status: "idle",
  conversation_url: "http://127.0.0.1:8000/api/conversations/conv-1",
  session_api_key: "session-key",
  workspace: { working_dir: "/home/me/project" },
} as unknown as AppConversation;

let clock = 0;
const base = (id: string, source: string) => ({
  id,
  source,
  timestamp: new Date(Date.UTC(2026, 11, 3, 12, 0, (clock += 1))).toISOString(),
});
const userMessage = (id: string, text: string) => ({
  ...base(id, "user"),
  llm_message: { role: "user", content: [{ type: "text", text }] },
});
const agentMessage = (id: string, text: string) => ({
  ...base(id, "agent"),
  llm_message: { role: "assistant", content: [{ type: "text", text }] },
});
const action = (id: string, actionBody: Record<string, unknown>) => ({
  ...base(id, "agent"),
  thought: [],
  action: actionBody,
  tool_name: "tool",
  tool_call_id: `call-${id}`,
  llm_response_id: "response",
  security_risk: "LOW",
});
const observation = (id: string, actionId: string) => ({
  ...base(id, "environment"),
  action_id: actionId,
  tool_name: "tool",
  tool_call_id: `call-${actionId}`,
  observation: { kind: "TerminalObservation", content: [] },
});
const statusUpdate = (id: string, value: string) => ({
  ...base(id, "environment"),
  kind: "ConversationStateUpdateEvent",
  key: "execution_status",
  value,
});

function activate(
  backend: Backend,
  found: AppConversation | null = conversation,
) {
  setRegisteredBackends([localBackend, cloudBackend]);
  setActiveSelection({ backendId: backend.id });
  const lookup = vi
    .spyOn(AgentServerConversationService, "batchGetAppConversations")
    .mockResolvedValue([found]);
  return {
    lookup,
    host: createCanvasExtensionConversationHost({
      extensionName: "game-studio",
      environment: getActiveBackend(),
      createConversation: vi.fn(),
      deleteConversation: vi.fn(),
    }),
  };
}

function mockHistory(events: unknown[], count = events.length) {
  vi.spyOn(EventService, "getEventCount").mockResolvedValue(count);
  return vi.spyOn(EventService, "searchEvents").mockResolvedValue({
    // The chat reads the newest page first.
    items: [...events].reverse() as OpenHandsEvent[],
    next_page_id: null,
  });
}

/** Starts a watch and waits for its socket. */
async function watchUntilSocket(
  host: ReturnType<typeof activate>["host"],
  items: CanvasExtensionConversationItem[],
  listener = (item: CanvasExtensionConversationItem) => {
    items.push(item);
  },
) {
  const dispose = host.conversation.watch!("conv-1", listener);
  await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
  const socket = FakeWebSocket.instances[0];
  socket.open();
  return { dispose, socket };
}

describe("host.conversation.watch", () => {
  beforeAll(async () => {
    // English copy, so step summaries read as the chat shows them.
    i18n.addResourceBundle(
      "en",
      OPENHANDS_I18N_NAMESPACE,
      Object.fromEntries(
        Object.entries(translations).map(([key, value]) => [
          key,
          (value as { en: string }).en,
        ]),
      ),
      true,
      true,
    );
    await i18n.changeLanguage("en");
  });

  beforeEach(() => {
    FakeWebSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeWebSocket);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    setActiveSelection(null);
    setRegisteredBackends([]);
  });

  it("delivers history oldest first, then the status, then live items", async () => {
    // Arrange
    const { host } = activate(localBackend);
    mockHistory([
      { ...base("system", "agent"), system_prompt: {}, tools: [] },
      userMessage("u1", "Make a space shooter"),
      agentMessage("a1", "On it."),
    ]);
    const items: CanvasExtensionConversationItem[] = [];

    // Act
    const { socket } = await watchUntilSocket(host, items);
    socket.durable(3, agentMessage("a2", "Done."));

    // Assert
    expect(items).toEqual([
      {
        type: "message",
        id: "u1",
        role: "user",
        text: "Make a space shooter",
      },
      { type: "message", id: "a1", role: "agent", text: "On it." },
      { type: "status", status: "idle" },
      { type: "message", id: "a2", role: "agent", text: "Done." },
    ]);
    // The socket resumes after the history page and authenticates.
    expect(socket.url).toBe(
      "ws://127.0.0.1:8000/sockets/session/conv-1?after_seq=2",
    );
    expect(JSON.parse(socket.sent[0])).toEqual({
      type: "auth",
      session_api_key: "session-key",
    });
  });

  it("delivers an event seen in history and on the socket once", async () => {
    const { host } = activate(localBackend);
    const seen = userMessage("u1", "Make a space shooter");
    mockHistory([seen]);
    const items: CanvasExtensionConversationItem[] = [];

    const { socket } = await watchUntilSocket(host, items);
    socket.durable(0, seen);
    socket.durable(1, agentMessage("a1", "On it."));
    socket.durable(1, agentMessage("a1", "On it."));

    expect(
      items.map((item) => (item.type === "status" ? item.status : item.id)),
    ).toEqual(["u1", "idle", "a1"]);
  });

  it("turns actions into steps, with paths only for file edits", async () => {
    // Arrange
    const { host } = activate(localBackend);
    mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];
    const { socket } = await watchUntilSocket(host, items);

    // Act
    socket.durable(
      0,
      action("edit", {
        kind: "FileEditorAction",
        command: "create",
        path: "/home/me/project/game/main.js",
      }),
    );
    socket.durable(1, observation("edit-result", "edit"));
    socket.durable(
      2,
      action("view", {
        kind: "FileEditorAction",
        command: "view",
        path: "/home/me/project/game/main.js",
      }),
    );
    socket.durable(
      3,
      action("outside", {
        kind: "StrReplaceEditorAction",
        command: "str_replace",
        path: "/etc/hosts",
      }),
    );
    socket.durable(
      4,
      action("run", { kind: "TerminalAction", command: "npm test" }),
    );
    socket.durable(
      5,
      action("finish", {
        kind: "FinishAction",
        message: "Your game is ready.",
      }),
    );

    // Assert
    expect(items.slice(1)).toEqual([
      {
        type: "step",
        id: "edit",
        summary: expect.stringContaining("/home/me/project/game/main.js"),
        paths: ["game/main.js"],
      },
      {
        type: "step",
        id: "view",
        summary: expect.stringContaining("/home/me/project/game/main.js"),
        paths: [],
      },
      {
        type: "step",
        id: "outside",
        summary: expect.stringContaining("/etc/hosts"),
        paths: [],
      },
      {
        type: "step",
        id: "run",
        summary: expect.stringContaining("npm test"),
        paths: [],
      },
      {
        type: "message",
        id: "finish",
        role: "agent",
        text: "Your game is ready.",
      },
    ]);
    // The summaries are plain text: the chat's <path>/<cmd> markup is gone.
    for (const item of items) {
      if (item.type === "step") expect(item.summary).not.toMatch(/[<>]/);
    }
  });

  it("turns a finished ACP tool call into one step with its edited paths", async () => {
    const { host } = activate(localBackend);
    mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];
    const { socket } = await watchUntilSocket(host, items);
    const call = {
      ...base("acp-start", "agent"),
      kind: "ACPToolCallEvent",
      tool_call_id: "toolu_1",
      title: "Write /home/me/project/game/main.js",
      tool_kind: "edit",
      status: "in_progress",
      raw_input: null,
      raw_output: null,
      content: null,
      is_error: false,
    };

    socket.durable(0, call);
    socket.durable(1, {
      ...call,
      ...base("acp-done", "agent"),
      status: "completed",
      content: [
        {
          type: "diff",
          path: "/home/me/project/game/main.js",
          oldText: null,
          newText: "boot();",
        },
      ],
    });

    expect(items.slice(1)).toEqual([
      {
        type: "step",
        id: "acp-done",
        summary: expect.stringContaining("/home/me/project/game/main.js"),
        paths: ["game/main.js"],
      },
    ]);
  });

  it("follows the execution status", async () => {
    const { host } = activate(localBackend);
    mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];
    const { socket } = await watchUntilSocket(host, items);

    socket.frame({
      type: "transient",
      event: statusUpdate("s1", "running"),
    });
    socket.durable(0, statusUpdate("s2", "running"));
    socket.durable(1, statusUpdate("s3", "finished"));
    socket.durable(2, statusUpdate("s4", "error"));

    expect(items).toEqual([
      { type: "status", status: "idle" },
      { type: "status", status: "running" },
      { type: "status", status: "idle" },
      { type: "status", status: "error" },
    ]);
  });

  it("applies the replay's newest status and drops the older connect snapshot", async () => {
    const { host } = activate(localBackend);
    mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];
    const { socket } = await watchUntilSocket(host, items);

    socket.frame({ type: "sync", from_seq: 0, through_seq: 1 });
    socket.durable(0, statusUpdate("s1", "finished"));
    socket.durable(1, statusUpdate("s2", "running"));
    socket.frame({
      type: "transient",
      event: {
        ...statusUpdate("snapshot", "idle"),
        key: "full_state",
        value: { execution_status: "idle" },
      },
    });

    expect(items).toEqual([
      { type: "status", status: "idle" },
      { type: "status", status: "running" },
    ]);
  });

  it("reports a Cloud sandbox that is still starting without connecting", async () => {
    const { host } = activate(cloudBackend, {
      ...conversation,
      sandbox_status: "STARTING",
      conversation_url: null,
      session_api_key: null,
    });
    mockHistory([userMessage("u1", "Make a space shooter")]);
    const items: CanvasExtensionConversationItem[] = [];

    host.conversation.watch!("conv-1", (item) => items.push(item));

    await vi.waitFor(() =>
      expect(items).toContainEqual({ type: "status", status: "starting" }),
    );
    expect(items[0]).toMatchObject({ type: "message", id: "u1" });
    expect(FakeWebSocket.instances).toHaveLength(0);
  });

  it.each([
    ["paused", "PAUSED"],
    ["deleted", "MISSING"],
    ["error", "ERROR"],
  ])(
    "reports a Cloud sandbox as %s without connecting",
    async (status, sandboxStatus) => {
      const { host } = activate(cloudBackend, {
        ...conversation,
        sandbox_status: sandboxStatus,
      } as AppConversation);
      mockHistory([userMessage("u1", "Make a space shooter")]);
      const items: CanvasExtensionConversationItem[] = [];

      const dispose = host.conversation.watch!("conv-1", (item) =>
        items.push(item),
      );

      await vi.waitFor(() =>
        expect(items).toEqual([
          expect.objectContaining({ type: "message", id: "u1" }),
          { type: "status", status },
        ]),
      );
      expect(FakeWebSocket.instances).toHaveLength(0);
      dispose();
    },
  );

  it("reports an unknown conversation as an error without throwing", async () => {
    const { host } = activate(localBackend, null);
    const searchEvents = mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];

    const dispose = host.conversation.watch!("missing", (item) =>
      items.push(item),
    );

    await vi.waitFor(() =>
      expect(items).toEqual([{ type: "status", status: "error" }]),
    );
    expect(searchEvents).not.toHaveBeenCalled();
    expect(FakeWebSocket.instances).toHaveLength(0);
    dispose();
  });

  it("reports a failed connect as an error and resumes when it comes back", async () => {
    // Arrange
    vi.useFakeTimers();
    const { host } = activate(localBackend);
    mockHistory([userMessage("u1", "Make a space shooter")]);
    const items: CanvasExtensionConversationItem[] = [];
    host.conversation.watch!("conv-1", (item) => items.push(item));
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));

    // Act: the first socket never opens.
    FakeWebSocket.instances[0].close();
    await vi.advanceTimersByTimeAsync(1_000);
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2));
    const retry = FakeWebSocket.instances[1];
    retry.open();
    retry.durable(1, agentMessage("a1", "On it."));

    // Assert
    expect(items).toEqual([
      expect.objectContaining({ id: "u1" }),
      { type: "status", status: "idle" },
      { type: "status", status: "error" },
      { type: "status", status: "idle" },
      expect.objectContaining({ id: "a1" }),
    ]);
    // The retry resumes from the cursor instead of reloading history.
    expect(retry.url).toContain("after_seq=0");
    expect(EventService.searchEvents).toHaveBeenCalledTimes(1);
  });

  it("stops delivery and closes the socket once disposed", async () => {
    const { host } = activate(localBackend);
    mockHistory([]);
    const items: CanvasExtensionConversationItem[] = [];
    const { dispose, socket } = await watchUntilSocket(host, items);

    dispose();
    socket.durable(0, agentMessage("a1", "Too late."));

    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    expect(items).toEqual([{ type: "status", status: "idle" }]);
  });

  it("opens no socket when disposed from a listener during history", async () => {
    // Arrange
    const { host } = activate(localBackend);
    mockHistory([userMessage("u1", "Hello")]);
    const items: CanvasExtensionConversationItem[] = [];

    // Act
    const dispose = host.conversation.watch!("conv-1", (item) => {
      items.push(item);
      dispose();
    });
    await vi.waitFor(() => expect(items).toHaveLength(1));

    // Assert
    expect(FakeWebSocket.instances).toHaveLength(0);
  });

  it("closes every watch when the App is deactivated", async () => {
    // Arrange
    const { host } = activate(localBackend);
    mockHistory([]);
    const first: CanvasExtensionConversationItem[] = [];
    const second: CanvasExtensionConversationItem[] = [];
    host.conversation.watch!("conv-1", (item) => first.push(item));
    host.conversation.watch!("conv-1", (item) => second.push(item));
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(2));

    // Act
    host.dispose();
    for (const socket of FakeWebSocket.instances) {
      socket.durable(0, agentMessage("a1", "Too late."));
    }

    // Assert
    expect(
      FakeWebSocket.instances.every(
        (socket) => socket.readyState === FakeWebSocket.CLOSED,
      ),
    ).toBe(true);
    expect([...first, ...second]).not.toContainEqual(
      expect.objectContaining({ id: "a1" }),
    );
    expect(() => host.conversation.watch!("conv-1", () => undefined)).toThrow(
      "no longer active",
    );
  });

  it("keeps delivering after a listener call throws", async () => {
    // Arrange
    const { host } = activate(localBackend);
    mockHistory([userMessage("u1", "Make a space shooter")]);
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const items: CanvasExtensionConversationItem[] = [];
    const listener = (item: CanvasExtensionConversationItem) => {
      items.push(item);
      if (item.type === "message" && item.id === "u1") {
        throw new Error("App bug");
      }
    };

    // Act
    const { socket } = await watchUntilSocket(host, items, listener);
    socket.durable(1, agentMessage("a1", "On it."));

    // Assert
    expect(items.map((item) => item.type)).toEqual([
      "message",
      "status",
      "message",
    ]);
    expect(console.error).toHaveBeenCalledWith(
      "Canvas App conversation listener failed",
      expect.any(Error),
    );
  });
});
