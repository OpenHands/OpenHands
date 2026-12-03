import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  batchGetCloudConversations,
  listCloudConversationFiles,
  readCloudConversationFile,
  resumeCloudSandbox,
} from "#/api/cloud/conversation-service.api";
import { batchGetCloudSandboxes } from "#/api/cloud/sandbox-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import AgentServerRuntimeService from "#/api/runtime-service/agent-server-runtime-service";
import { createCanvasExtensionConversationHost } from "./canvas-extension-conversation-host";

vi.mock("#/api/cloud/conversation-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/conversation-service.api")
  >()),
  batchGetCloudConversations: vi.fn(),
  listCloudConversationFiles: vi.fn(),
  readCloudConversationFile: vi.fn(),
  resumeCloudSandbox: vi.fn(),
}));
vi.mock("#/api/cloud/sandbox-service.api", () => ({
  batchGetCloudSandboxes: vi.fn(),
}));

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

const localConversation = {
  id: "conv-1",
  sandbox_id: null,
  sandbox_status: null,
  selected_repository: null,
  conversation_url: "http://127.0.0.1:8000/api/conversations/conv-1",
  session_api_key: "local-key",
  workspace: { working_dir: "/home/me/project" },
} as unknown as AppConversation;
const cloudConversation = {
  ...localConversation,
  sandbox_id: "sandbox-1",
  sandbox_status: "RUNNING",
  conversation_url:
    "https://abc.prod-runtime.all-hands.dev/api/conversations/conv-1",
  session_api_key: "session-key",
  workspace: { working_dir: "/workspace/project" },
} as unknown as AppConversation;

const cases = [
  { kind: "local", backend: localBackend, conversation: localConversation },
  { kind: "cloud", backend: cloudBackend, conversation: cloudConversation },
] as const;

function activate(backend: Backend, conversation: AppConversation) {
  setRegisteredBackends([localBackend, cloudBackend]);
  setActiveSelection({ backendId: backend.id });
  vi.spyOn(
    AgentServerConversationService,
    "batchGetAppConversations",
  ).mockResolvedValue([conversation]);
  vi.mocked(batchGetCloudConversations).mockResolvedValue([conversation]);
  return createCanvasExtensionConversationHost({
    extensionName: "game-studio",
    environment: getActiveBackend(),
  });
}

function mockLocalListing(stdout: string) {
  return vi
    .spyOn(AgentServerRuntimeService, "executeCommand")
    .mockResolvedValue({ exit_code: 0, stdout, stderr: "" });
}

describe("createCanvasExtensionConversationHost", () => {
  beforeEach(() => {
    vi.mocked(listCloudConversationFiles).mockReset();
    vi.mocked(readCloudConversationFile).mockReset();
    vi.mocked(batchGetCloudSandboxes).mockReset();
    vi.mocked(resumeCloudSandbox).mockReset();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    setActiveSelection(null);
    setRegisteredBackends([]);
  });

  describe("conversation.getPreviewUrls", () => {
    it("returns the cloud sandbox's worker URLs", async () => {
      // Arrange
      const host = activate(cloudBackend, cloudConversation);
      vi.mocked(batchGetCloudSandboxes).mockResolvedValue([
        {
          exposed_urls: [
            { name: "VSCODE", url: "https://vscode.example" },
            { name: "WORKER_1", url: "https://work-1.example" },
            { name: "WORKER_2", url: "https://work-2.example" },
          ],
        } as never,
      ]);

      // Act
      const urls = await host.conversation.getPreviewUrls("conv-1");

      // Assert
      expect(batchGetCloudSandboxes).toHaveBeenCalledWith(["sandbox-1"]);
      expect(urls).toEqual([
        { name: "WORKER_1", url: "https://work-1.example" },
        { name: "WORKER_2", url: "https://work-2.example" },
      ]);
    });

    it("returns no URLs on a local Agent Server", async () => {
      const host = activate(localBackend, localConversation);

      await expect(host.conversation.getPreviewUrls("conv-1")).resolves.toEqual(
        [],
      );
      expect(batchGetCloudSandboxes).not.toHaveBeenCalled();
    });
  });

  describe("conversation.send", () => {
    it.each(cases)(
      "sends a user message on a $kind backend",
      async ({ backend, conversation }) => {
        // Arrange
        const host = activate(backend, conversation);
        const sendMessage = vi
          .spyOn(AgentServerConversationService, "sendMessage")
          .mockResolvedValue({} as never);

        // Act
        await host.conversation.send("conv-1", "Make the title red");

        // Assert
        expect(sendMessage).toHaveBeenCalledWith(
          "conv-1",
          {
            role: "user",
            content: [{ type: "text", text: "Make the title red" }],
          },
          expect.anything(),
        );
      },
    );

    it("refuses a conversation whose sandbox is gone", async () => {
      const host = activate(cloudBackend, {
        ...cloudConversation,
        sandbox_status: "MISSING",
      });
      const sendMessage = vi.spyOn(
        AgentServerConversationService,
        "sendMessage",
      );

      await expect(host.conversation.send("conv-1", "hi")).rejects.toThrow(
        "read-only",
      );
      expect(sendMessage).not.toHaveBeenCalled();
    });

    it("refuses a paused cloud sandbox like the send path does", async () => {
      const host = activate(cloudBackend, {
        ...cloudConversation,
        sandbox_status: "PAUSED",
        conversation_url: null,
        session_api_key: null,
      });

      await expect(host.conversation.send("conv-1", "hi")).rejects.toThrow(
        "still starting",
      );
    });

    it.each([
      ["empty text", "conv-1", "  ", "needs some text"],
      ["an empty conversation id", "", "hi", "conversation id is required"],
    ])("rejects %s", async (_label, conversationId, text, message) => {
      const host = activate(localBackend, localConversation);

      await expect(
        host.conversation.send(conversationId, text),
      ).rejects.toThrow(message);
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).not.toHaveBeenCalled();
    });

    it("rejects an unknown conversation", async () => {
      const host = activate(localBackend, localConversation);
      vi.mocked(
        AgentServerConversationService.batchGetAppConversations,
      ).mockResolvedValue([null]);

      await expect(host.conversation.send("nope", "hi")).rejects.toThrow(
        'Conversation "nope" was not found.',
      );
    });
  });

  describe("conversation.exists", () => {
    it.each(cases)(
      "returns the ids that still exist, in order, with one lookup ($kind)",
      async ({ backend, conversation }) => {
        const host = activate(backend, conversation);
        const lookup = vi
          .mocked(AgentServerConversationService.batchGetAppConversations)
          .mockResolvedValue([conversation, null, conversation]);

        await expect(
          host.conversation.exists!(["conv-1", "gone", "conv-3"]),
        ).resolves.toEqual(["conv-1", "conv-3"]);
        expect(lookup).toHaveBeenCalledOnce();
        expect(lookup).toHaveBeenCalledWith(["conv-1", "gone", "conv-3"]);
      },
    );

    it("answers an empty list without a request", async () => {
      const host = activate(localBackend, localConversation);

      await expect(host.conversation.exists!([])).resolves.toEqual([]);
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).not.toHaveBeenCalled();
    });

    it.each([
      ["a non-list", "conv-1", "at most 99"],
      [
        "100 ids, past the backends' batch limit",
        Array.from({ length: 100 }, (_, i) => `c${i}`),
        "at most 99",
      ],
      ["an empty id", ["conv-1", " "], "conversation id is required"],
    ])("rejects %s before any request", async (_label, ids, message) => {
      const host = activate(localBackend, localConversation);

      await expect(
        host.conversation.exists!(ids as unknown as string[]),
      ).rejects.toThrow(message);
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).not.toHaveBeenCalled();
    });

    it("rejects once the App is deactivated", async () => {
      const host = activate(localBackend, localConversation);
      host.dispose();

      await expect(host.conversation.exists!(["conv-1"])).rejects.toThrow(
        "App game-studio is no longer active.",
      );
    });
  });

  describe("conversation.delete", () => {
    function activateWithDelete(
      backend: Backend,
      conversation: AppConversation,
    ) {
      activate(backend, conversation).dispose();
      const deleteConversation = vi.fn().mockResolvedValue(undefined);
      const host = createCanvasExtensionConversationHost({
        extensionName: "game-studio",
        environment: getActiveBackend(),
        deleteConversation,
      });
      return { host, deleteConversation };
    }

    it("is absent when Canvas passes no delete", () => {
      const host = activate(localBackend, localConversation);
      expect(host.conversation.delete).toBeUndefined();
    });

    it.each(cases)(
      "deletes through Canvas's own delete ($kind)",
      async ({ backend, conversation }) => {
        const { host, deleteConversation } = activateWithDelete(
          backend,
          conversation,
        );

        await expect(
          host.conversation.delete!("conv-1"),
        ).resolves.toBeUndefined();
        expect(deleteConversation).toHaveBeenCalledExactlyOnceWith("conv-1");
      },
    );

    it("resolves without deleting a conversation that no longer exists", async () => {
      const { host, deleteConversation } = activateWithDelete(
        localBackend,
        localConversation,
      );
      vi.mocked(
        AgentServerConversationService.batchGetAppConversations,
      ).mockResolvedValue([null]);

      await expect(host.conversation.delete!("gone")).resolves.toBeUndefined();
      expect(deleteConversation).not.toHaveBeenCalled();
    });

    it("rejects an empty id, and any call once the App is deactivated", async () => {
      const { host, deleteConversation } = activateWithDelete(
        localBackend,
        localConversation,
      );
      await expect(host.conversation.delete!(" ")).rejects.toThrow(
        "conversation id is required",
      );
      host.dispose();
      await expect(host.conversation.delete!("conv-1")).rejects.toThrow(
        "App game-studio is no longer active.",
      );
      expect(deleteConversation).not.toHaveBeenCalled();
    });

    it("does not delete when the App is deactivated during the lookup", async () => {
      const { host, deleteConversation } = activateWithDelete(
        localBackend,
        localConversation,
      );
      let answer: (value: (AppConversation | null)[]) => void = () => {};
      vi.mocked(
        AgentServerConversationService.batchGetAppConversations,
      ).mockReturnValue(
        new Promise((resolve) => {
          answer = resolve;
        }),
      );

      const deleting = host.conversation.delete!("conv-1");
      host.dispose();
      answer([localConversation]);

      await expect(deleting).rejects.toThrow("no longer active");
      expect(deleteConversation).not.toHaveBeenCalled();
    });
  });

  describe("conversation.wake", () => {
    const paused = {
      ...cloudConversation,
      sandbox_status: "PAUSED",
      conversation_url: null,
      session_api_key: null,
    } as unknown as AppConversation;
    const starting = {
      ...paused,
      sandbox_status: "STARTING",
    } as AppConversation;

    /** Answers each lookup with the next conversation, the last one repeating. */
    function lookups(...answers: (AppConversation | null | Error)[]) {
      const lookup = vi.mocked(
        AgentServerConversationService.batchGetAppConversations,
      );
      lookup.mockReset();
      answers.forEach((answer, index) => {
        const mock =
          index === answers.length - 1
            ? lookup.mockImplementation
            : lookup.mockImplementationOnce;
        mock.call(lookup, async () => {
          if (answer instanceof Error) throw answer;
          return [answer];
        });
      });
      return lookup;
    }

    it.each(cases)(
      "resolves at once for a running $kind conversation",
      async ({ backend, conversation }) => {
        const host = activate(backend, conversation);

        await expect(
          host.conversation.wake!("conv-1"),
        ).resolves.toBeUndefined();
        expect(resumeCloudSandbox).not.toHaveBeenCalled();
      },
    );

    it("resumes a paused cloud sandbox once and resolves when it runs", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      const lookup = lookups(paused, paused, starting, cloudConversation);
      let settled = false;

      const woken = host.conversation.wake!("conv-1").then(() => {
        settled = true;
      });
      await vi.advanceTimersByTimeAsync(4_000);

      expect(settled).toBe(false);
      await vi.advanceTimersByTimeAsync(2_000);
      await woken;
      expect(resumeCloudSandbox).toHaveBeenCalledTimes(1);
      expect(resumeCloudSandbox).toHaveBeenCalledWith("sandbox-1");
      expect(lookup).toHaveBeenCalledTimes(4);
    });

    it("shares one wake between calls for the same conversation", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      // Without sharing, both calls would see the first two lookups paused.
      lookups(paused, paused, cloudConversation);

      const both = Promise.all([
        host.conversation.wake!("conv-1"),
        host.conversation.wake!("conv-1"),
      ]);
      await vi.advanceTimersByTimeAsync(4_000);

      await expect(both).resolves.toEqual([undefined, undefined]);
      expect(resumeCloudSandbox).toHaveBeenCalledTimes(1);
    });

    it.each([
      ["gone for good", "MISSING", "its sandbox is gone"],
      ["failed", "ERROR", "its sandbox failed"],
    ])(
      "rejects a sandbox that is %s without resuming it",
      async (_label, sandboxStatus, message) => {
        const host = activate(cloudBackend, {
          ...paused,
          sandbox_status: sandboxStatus,
        } as unknown as AppConversation);

        await expect(host.conversation.wake!("conv-1")).rejects.toThrow(
          message,
        );
        expect(resumeCloudSandbox).not.toHaveBeenCalled();
      },
    );

    it("rejects an unknown conversation without retrying", async () => {
      const host = activate(cloudBackend, paused);
      const lookup = lookups(null);

      await expect(host.conversation.wake!("nope")).rejects.toThrow(
        'Conversation "nope" was not found.',
      );
      expect(lookup).toHaveBeenCalledTimes(1);
    });

    it("rejects a paused conversation it has no way to resume", async () => {
      const host = activate(localBackend, {
        ...localConversation,
        sandbox_status: "PAUSED",
      } as unknown as AppConversation);

      await expect(host.conversation.wake!("conv-1")).rejects.toThrow(
        "cannot be woken on this backend",
      );
      expect(resumeCloudSandbox).not.toHaveBeenCalled();
    });

    it("tries a failed resume again on the next check", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      lookups(paused, paused, cloudConversation);
      vi.mocked(resumeCloudSandbox)
        .mockRejectedValueOnce(new Error("502"))
        .mockResolvedValue(undefined);

      const woken = host.conversation.wake!("conv-1");
      await vi.advanceTimersByTimeAsync(4_000);

      await expect(woken).resolves.toBeUndefined();
      expect(resumeCloudSandbox).toHaveBeenCalledTimes(2);
    });

    it("gives up after three failed checks in a row", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      const lookup = lookups(
        new Error("blip"),
        new Error("blip"),
        new Error("down"),
      );

      const woken = host.conversation.wake!("conv-1");
      const failed = expect(woken).rejects.toThrow("down");
      await vi.advanceTimersByTimeAsync(4_000);

      await failed;
      expect(lookup).toHaveBeenCalledTimes(3);
    });

    it("rejects a sandbox that does not start within three minutes", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      lookups(paused, starting);

      const woken = host.conversation.wake!("conv-1");
      const failed = expect(woken).rejects.toThrow("did not start in time");
      await vi.advanceTimersByTimeAsync(182_000);

      await failed;
      expect(resumeCloudSandbox).toHaveBeenCalledTimes(1);
    });

    it("stops waiting once the App is deactivated", async () => {
      vi.useFakeTimers();
      const host = activate(cloudBackend, paused);
      const lookup = lookups(paused, starting);

      const woken = host.conversation.wake!("conv-1");
      const failed = expect(woken).rejects.toThrow("no longer active");
      await vi.advanceTimersByTimeAsync(2_000);
      const checks = lookup.mock.calls.length;
      host.dispose();
      await vi.advanceTimersByTimeAsync(10_000);

      await failed;
      expect(lookup).toHaveBeenCalledTimes(checks);
    });

    it("rejects an empty conversation id before any lookup", async () => {
      const host = activate(cloudBackend, paused);

      await expect(host.conversation.wake!("")).rejects.toThrow(
        "conversation id is required",
      );
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).not.toHaveBeenCalled();
    });
  });

  describe("workspace.list", () => {
    it("lists a local directory's direct children with the Files tab listing", async () => {
      // Arrange
      const host = activate(localBackend, localConversation);
      const executeCommand = mockLocalListing("./a.ts\n./b/c.ts\n./b/d/e.ts\n");

      // Act
      const entries = await host.workspace.list("conv-1", "src");

      // Assert
      expect(executeCommand).toHaveBeenCalledWith(
        localConversation.conversation_url,
        "local-key",
        expect.stringContaining("find ."),
        "/home/me/project/src",
        30,
        "conv-1",
      );
      expect(entries).toEqual([
        { path: "src/a.ts", name: "a.ts", isDirectory: false },
        { path: "src/b", name: "b", isDirectory: true },
      ]);
    });

    it("lists the cloud workspace root through the cloud files API", async () => {
      const host = activate(cloudBackend, cloudConversation);
      vi.mocked(listCloudConversationFiles).mockResolvedValue([
        "index.html",
        "game/main.pck",
      ]);

      const entries = await host.workspace.list("conv-1");

      expect(listCloudConversationFiles).toHaveBeenCalledWith(
        "conv-1",
        "/workspace/project",
      );
      expect(entries).toEqual([
        { path: "game", name: "game", isDirectory: true },
        { path: "index.html", name: "index.html", isDirectory: false },
      ]);
    });

    it("propagates a failed listing", async () => {
      const host = activate(localBackend, localConversation);
      vi.spyOn(AgentServerRuntimeService, "executeCommand").mockResolvedValue({
        exit_code: 2,
        stdout: "",
        stderr: "permission denied",
      });

      await expect(host.workspace.list("conv-1")).rejects.toThrow(
        "permission denied",
      );
    });

    it("shares identical calls and allows 5 requests per second per conversation", async () => {
      // Arrange
      vi.useFakeTimers({ toFake: ["Date"] });
      const host = activate(localBackend, localConversation);
      const executeCommand = mockLocalListing("./a.ts\n");

      // Act
      const shared = await Promise.all([
        host.workspace.list("conv-1"),
        host.workspace.list("conv-1"),
      ]);
      await Promise.all(
        ["b", "c", "d", "e"].map((path) => host.workspace.list("conv-1", path)),
      );
      const overLimit = host.workspace.list("conv-1", "f");

      // Assert
      expect(shared[0]).toBe(shared[1]);
      expect(executeCommand).toHaveBeenCalledTimes(5);
      await expect(overLimit).rejects.toThrow("5 requests per second");
      vi.advanceTimersByTime(1000);
      await expect(host.workspace.list("conv-1", "f")).resolves.toHaveLength(1);
    });
    it("counts every spelling of one conversation id against one budget", async () => {
      // Arrange
      vi.useFakeTimers({ toFake: ["Date"] });
      const id = "0123456789abcdef0123456789abcdef";
      // The backend parses ids as UUIDs, so these all name one conversation.
      const host = activate(localBackend, { ...localConversation, id });
      const executeCommand = mockLocalListing("./a.ts\n");
      await Promise.all(
        ["a", "b", "c", "d", "e"].map((path) => host.workspace.list(id, path)),
      );

      // Act
      const otherSpelling = host.workspace.list(id.toUpperCase(), "f");

      // Assert
      await expect(otherSpelling).rejects.toThrow("5 requests per second");
      expect(executeCommand).toHaveBeenCalledTimes(5);
    });
  });

  describe("workspace reads", () => {
    it.each(cases)(
      "returns a file's exact bytes on a $kind backend",
      async ({ backend, conversation }) => {
        // Arrange
        const host = activate(backend, conversation);
        const bytes = new Uint8Array([0, 255, 71, 68, 80, 67, 0, 128]);
        const downloadFile = vi
          .spyOn(AgentServerRuntimeService, "downloadFile")
          .mockResolvedValue(bytes.buffer);

        // Act
        const result = await host.workspace.readBytes(
          "conv-1",
          "build/game.pck",
        );

        // Assert
        expect(downloadFile).toHaveBeenCalledWith(
          conversation.conversation_url,
          conversation.session_api_key,
          `${conversation.workspace?.working_dir}/build/game.pck`,
        );
        expect(new Uint8Array(result)).toEqual(bytes);
      },
    );

    it("reads local text through the Agent Server download", async () => {
      const host = activate(localBackend, localConversation);
      vi.spyOn(AgentServerRuntimeService, "downloadFile").mockResolvedValue(
        new TextEncoder().encode("héllo").buffer,
      );

      await expect(
        host.workspace.readText("conv-1", "./README.md"),
      ).resolves.toBe("héllo");
    });

    it("reads cloud text through the cloud file API", async () => {
      const host = activate(cloudBackend, cloudConversation);
      vi.mocked(readCloudConversationFile).mockResolvedValue("<h1>Hi</h1>");

      await expect(
        host.workspace.readText("conv-1", "index.html"),
      ).resolves.toBe("<h1>Hi</h1>");
      expect(readCloudConversationFile).toHaveBeenCalledWith(
        "conv-1",
        "/workspace/project/index.html",
      );
    });

    it("waits for a paused cloud sandbox before reading bytes", async () => {
      const host = activate(cloudBackend, {
        ...cloudConversation,
        conversation_url: null,
      });
      const downloadFile = vi.spyOn(AgentServerRuntimeService, "downloadFile");

      await expect(
        host.workspace.readBytes("conv-1", "game.pck"),
      ).rejects.toThrow("still starting");
      expect(downloadFile).not.toHaveBeenCalled();
    });

    it("propagates a failed download", async () => {
      const host = activate(localBackend, localConversation);
      vi.spyOn(AgentServerRuntimeService, "downloadFile").mockRejectedValue(
        new Error("404 Not Found"),
      );

      await expect(
        host.workspace.readText("conv-1", "missing.txt"),
      ).rejects.toThrow("404 Not Found");
    });
  });

  it.each(["../secrets", "a/../../b", "/etc/passwd", "C:\\Windows", ""])(
    "rejects the path %j before any request",
    async (path) => {
      const host = activate(localBackend, localConversation);

      await expect(host.workspace.readText("conv-1", path)).rejects.toThrow(
        /workspace/,
      );
      await expect(host.workspace.readBytes("conv-1", path)).rejects.toThrow(
        /workspace/,
      );
      if (path) {
        await expect(host.workspace.list("conv-1", path)).rejects.toThrow(
          /workspace/,
        );
      }
      expect(
        AgentServerConversationService.batchGetAppConversations,
      ).not.toHaveBeenCalled();
    },
  );

  it("rejects every call once disposed", async () => {
    // Arrange
    const host = activate(localBackend, localConversation);
    const sendMessage = vi.spyOn(AgentServerConversationService, "sendMessage");

    // Act
    host.dispose();

    // Assert
    await expect(host.conversation.getPreviewUrls("conv-1")).rejects.toThrow(
      "App game-studio is no longer active.",
    );
    await expect(host.conversation.send("conv-1", "hi")).rejects.toThrow(
      "no longer active",
    );
    await expect(host.workspace.list("conv-1")).rejects.toThrow(
      "no longer active",
    );
    await expect(host.workspace.readBytes("conv-1", "a.txt")).rejects.toThrow(
      "no longer active",
    );
    expect(
      AgentServerConversationService.batchGetAppConversations,
    ).not.toHaveBeenCalled();
    expect(sendMessage).not.toHaveBeenCalled();
  });

  describe("a call in flight when the App is deactivated", () => {
    function deferred<T>() {
      let resolve!: (value: T) => void;
      const promise = new Promise<T>((done) => {
        resolve = done;
      });
      return { promise, resolve };
    }

    it("rejects once the conversation lookup returns", async () => {
      // Arrange
      const host = activate(localBackend, localConversation);
      const lookup = deferred<AppConversation[]>();
      vi.mocked(
        AgentServerConversationService.batchGetAppConversations,
      ).mockReturnValue(lookup.promise as never);
      const urls = host.conversation.getPreviewUrls("conv-1");

      // Act
      host.dispose();
      lookup.resolve([localConversation]);

      // Assert
      await expect(urls).rejects.toThrow("no longer active");
    });

    it("rejects once the sandbox lookup returns", async () => {
      // Arrange
      const host = activate(cloudBackend, cloudConversation);
      const sandboxes = deferred<never[]>();
      vi.mocked(batchGetCloudSandboxes).mockReturnValue(sandboxes.promise);
      const urls = host.conversation.getPreviewUrls("conv-1");
      await vi.waitFor(() => expect(batchGetCloudSandboxes).toHaveBeenCalled());

      // Act
      host.dispose();
      sandboxes.resolve([]);

      // Assert
      await expect(urls).rejects.toThrow("no longer active");
    });

    it("rejects once the listing returns", async () => {
      // Arrange
      const host = activate(localBackend, localConversation);
      const listing = deferred<{
        exit_code: number;
        stdout: string;
        stderr: string;
      }>();
      const executeCommand = vi
        .spyOn(AgentServerRuntimeService, "executeCommand")
        .mockReturnValue(listing.promise as never);
      const entries = host.workspace.list("conv-1");
      await vi.waitFor(() => expect(executeCommand).toHaveBeenCalled());

      // Act
      host.dispose();
      listing.resolve({ exit_code: 0, stdout: "./a.txt\n", stderr: "" });

      // Assert
      await expect(entries).rejects.toThrow("no longer active");
    });

    it.each(cases)(
      "rejects once a download returns on a $kind backend",
      async ({ backend, conversation }) => {
        // Arrange
        const host = activate(backend, conversation);
        const download = deferred<ArrayBuffer>();
        const downloadFile = vi
          .spyOn(AgentServerRuntimeService, "downloadFile")
          .mockReturnValue(download.promise);
        const bytes = host.workspace.readBytes("conv-1", "game.pck");
        await vi.waitFor(() => expect(downloadFile).toHaveBeenCalled());

        // Act
        host.dispose();
        download.resolve(new Uint8Array([1]).buffer);

        // Assert
        await expect(bytes).rejects.toThrow("no longer active");
      },
    );

    it("rejects once a cloud text read returns", async () => {
      // Arrange
      const host = activate(cloudBackend, cloudConversation);
      const read = deferred<string>();
      vi.mocked(readCloudConversationFile).mockReturnValue(read.promise);
      const text = host.workspace.readText("conv-1", "index.html");
      await vi.waitFor(() =>
        expect(readCloudConversationFile).toHaveBeenCalled(),
      );

      // Act
      host.dispose();
      read.resolve("<h1>Hi</h1>");

      // Assert
      await expect(text).rejects.toThrow("no longer active");
    });

    it("does not post a message that was still being prepared", async () => {
      // Arrange
      const host = activate(cloudBackend, cloudConversation);
      const runtime = deferred<AppConversation[]>();
      vi.mocked(batchGetCloudConversations).mockReturnValue(
        runtime.promise as never,
      );
      const sendMessage = vi
        .spyOn(AgentServerConversationService, "sendMessage")
        .mockResolvedValue({} as never);
      const sent = host.conversation.send("conv-1", "hi");
      await vi.waitFor(() =>
        expect(batchGetCloudConversations).toHaveBeenCalled(),
      );

      // Act
      host.dispose();
      runtime.resolve([cloudConversation]);

      // Assert
      await expect(sent).rejects.toThrow("no longer active");
      expect(sendMessage).not.toHaveBeenCalled();
    });
  });

  it("rejects calls once another backend is active", async () => {
    const host = activate(localBackend, localConversation);
    setActiveSelection({ backendId: cloudBackend.id });

    await expect(host.workspace.list("conv-1")).rejects.toThrow();
    expect(
      AgentServerConversationService.batchGetAppConversations,
    ).not.toHaveBeenCalled();
  });
});
