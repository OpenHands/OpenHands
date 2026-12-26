import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  batchGetCloudConversations,
  resumeCloudSandbox,
} from "#/api/cloud/conversation-service.api";
import { batchGetCloudSandboxes } from "#/api/cloud/sandbox-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { createCanvasExtensionConversationHost } from "./canvas-extension-conversation-host";

vi.mock("#/api/cloud/conversation-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/conversation-service.api")
  >()),
  batchGetCloudConversations: vi.fn(),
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
    createConversation: vi.fn(),
    deleteConversation: vi.fn(),
  });
}

describe("createCanvasExtensionConversationHost", () => {
  beforeEach(() => {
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

    it.each([
      ["is gone", "MISSING", "read-only: its sandbox is gone"],
      ["failed", "ERROR", "read-only: its sandbox failed"],
    ])(
      "refuses a conversation whose sandbox %s",
      async (_label, sandboxStatus, message) => {
        const host = activate(cloudBackend, {
          ...cloudConversation,
          sandbox_status: sandboxStatus,
        } as unknown as AppConversation);
        const sendMessage = vi.spyOn(
          AgentServerConversationService,
          "sendMessage",
        );

        await expect(host.conversation.send("conv-1", "hi")).rejects.toThrow(
          message,
        );
        expect(sendMessage).not.toHaveBeenCalled();
      },
    );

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
        createConversation: vi.fn(),
        deleteConversation,
      });
      return { host, deleteConversation };
    }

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

    it("deletes by the id the backend returned, not the App's spelling", async () => {
      const { host, deleteConversation } = activateWithDelete(
        localBackend,
        localConversation,
      );

      await host.conversation.delete!("CONV-1");

      expect(deleteConversation).toHaveBeenCalledExactlyOnceWith("conv-1");
    });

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
      expect(resumeCloudSandbox).toHaveBeenCalledWith(
        "sandbox-1",
        expect.any(Function),
      );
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
  });

  it("rejects calls once another backend is active", async () => {
    const host = activate(localBackend, localConversation);
    setActiveSelection({ backendId: cloudBackend.id });

    await expect(host.conversation.getPreviewUrls("conv-1")).rejects.toThrow();
    expect(
      AgentServerConversationService.batchGetAppConversations,
    ).not.toHaveBeenCalled();
  });
});
