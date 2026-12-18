import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { QueryClientProvider } from "@tanstack/react-query";
import toast, { Toaster } from "react-hot-toast";

import { HomeChatLauncher } from "#/components/features/home/home-chat-launcher";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import WorkspacesService from "#/api/workspaces-service/workspaces-service.api";
import { HOME_PROMPT_DRAFT_KEY } from "#/hooks/chat/use-draft-persistence";
import { createAgentServerQueryClient } from "#/query-client-config";
import { useConversationStore } from "#/stores/conversation-store";
import type { SendMessageWithAttachmentsResult } from "#/utils/send-message-with-attachments";

const mockNavigate = vi.hoisted(() => vi.fn());
const mockSendMessageWithAttachments = vi.hoisted(() => vi.fn());

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

vi.mock("#/context/navigation-context", () => ({
  useNavigation: () => ({
    currentPath: "/",
    conversationId: null,
    isNavigating: false,
    navigate: mockNavigate,
  }),
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: {
      id: "local-id",
      name: "Local",
      host: "http://localhost:3000",
      apiKey: "test",
      kind: "local" as const,
    },
    orgId: null,
  }),
}));

vi.mock("#/hooks/use-llm-configured", () => ({
  useLlmConfigured: () => ({ isConfigured: true, isLoading: false }),
}));

vi.mock("#/hooks/query/use-conversation-workspace", () => ({
  useConversationWorkspace: () => ({
    isolated: false,
    dockerSelectable: false,
    serverInfoLoading: false,
    unsupportedMessage: null,
  }),
}));

vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => ({ trackConversationCreated: vi.fn() }),
}));

vi.mock("#/utils/send-message-with-attachments", () => ({
  sendMessageWithAttachments: (...args: unknown[]) =>
    mockSendMessageWithAttachments(...args),
}));

vi.mock("#/components/features/chat/components/chat-input-actions", () => ({
  ChatInputActions: ({ handleSubmit }: { handleSubmit: () => void }) => (
    <button type="button" data-testid="submit-button" onClick={handleSubmit} />
  ),
}));

vi.mock(
  "#/components/features/automations/recommended-automations-launcher",
  () => ({ RecommendedAutomationsLauncher: () => null }),
);

vi.mock(
  "#/components/features/home/featured-automations/pinned-automations-dashboard",
  () => ({ PinnedAutomationsDashboard: () => null }),
);

vi.mock(
  "#/components/features/home/featured-automations/running-automations-list",
  () => ({ RunningAutomationsList: () => null }),
);

const originalInnerText = Object.getOwnPropertyDescriptor(
  HTMLElement.prototype,
  "innerText",
);

const renderLauncher = () =>
  render(
    <QueryClientProvider client={createAgentServerQueryClient()}>
      <HomeChatLauncher />
      <Toaster />
    </QueryClientProvider>,
  );

describe("HomeChatLauncher local attachment upload progress", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockSendMessageWithAttachments.mockReset();
    useConversationStore.getState().clearAllFiles();
    useConversationStore.getState().clearMessageRestoreIfEmpty();
    sessionStorage.removeItem(HOME_PROMPT_DRAFT_KEY);

    Object.defineProperty(HTMLElement.prototype, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
      set(value: string) {
        this.textContent = value;
      },
    });
    vi.stubGlobal(
      "matchMedia",
      vi.fn().mockReturnValue({
        matches: true,
        media: "(prefers-reduced-motion)",
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }),
    );
    vi.spyOn(WorkspacesService, "listWorkspaces").mockResolvedValue({
      workspaces: [],
      workspaceParents: [],
    });
    vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
      profiles: [],
      active_profile: null,
    } as never);
    vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
      profiles: [
        { id: "default-id", name: "default", agent_kind: "openhands" },
      ],
      active_agent_profile_id: "default-id",
    } as never);
    vi.spyOn(AgentProfilesService, "getProfile").mockResolvedValue({
      profile: { name: "default" },
    } as never);
  });

  afterEach(() => {
    if (originalInnerText) {
      Object.defineProperty(
        HTMLElement.prototype,
        "innerText",
        originalInnerText,
      );
    } else {
      Reflect.deleteProperty(HTMLElement.prototype, "innerText");
    }
    toast.remove();
    sessionStorage.removeItem(HOME_PROMPT_DRAFT_KEY);
    useConversationStore.getState().clearAllFiles();
    useConversationStore.getState().clearMessageRestoreIfEmpty();
    vi.restoreAllMocks();
  });

  it("keeps the prompt visible and renders file upload progress while a local direct upload is pending", async () => {
    const file = new File(["notes"], "notes.txt", { type: "text/plain" });
    useConversationStore.getState().addFiles([file]);

    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockResolvedValue({
      id: "conv-local-1",
      status: "READY",
      app_conversation_id: "conv-local-1",
      request: { initial_message: null, plugins: null },
    } as never);

    let resolveUpload!: (value: SendMessageWithAttachmentsResult) => void;
    let capturedOnFileProgress:
      ((fileName: string, percent: number) => void) | undefined;
    mockSendMessageWithAttachments.mockImplementation(
      (options: {
        onFileProgress?: (fileName: string, percent: number) => void;
      }) => {
        capturedOnFileProgress = options.onFileProgress;
        return new Promise<SendMessageWithAttachmentsResult>((resolve) => {
          resolveUpload = resolve;
        });
      },
    );

    renderLauncher();
    const input = await screen.findByTestId("chat-input");
    input.textContent = "Read my notes";
    fireEvent.input(input);
    await userEvent.setup().click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(mockSendMessageWithAttachments).toHaveBeenCalledTimes(1),
    );
    expect(capturedOnFileProgress).toBeTypeOf("function");

    // Prompt stays visible and composer stays dimmed/read-only while uploading.
    expect(input).toHaveTextContent("Read my notes");
    expect(input).not.toHaveAttribute("contenteditable", "true");
    expect(screen.getByTestId("chat-composer-uploading")).toHaveAttribute(
      "data-uploading",
      "true",
    );
    expect(mockNavigate).not.toHaveBeenCalled();

    // Intermediate progress updates render on the attachment card.
    act(() => {
      capturedOnFileProgress?.("notes.txt", 42);
    });
    expect(screen.getByTestId("upload-progress-notes.txt")).toHaveTextContent(
      "42%",
    );

    await act(async () => {
      resolveUpload({
        text: "Read my notes",
        content: "Read my notes",
        imageUrls: [],
        fileUrls: ["notes.txt"],
        timestamp: new Date().toISOString(),
      });
    });

    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/conversations/conv-local-1"),
    );
    await waitFor(() =>
      expect(screen.getByTestId("chat-composer-uploading")).not.toHaveAttribute(
        "data-uploading",
      ),
    );
    expect(useConversationStore.getState().fileUploadProgress).toEqual({});
    expect(useConversationStore.getState().files).toEqual([]);
  });

  it("clears the launch upload progress in finally when local direct upload fails", async () => {
    const file = new File(["notes"], "notes.txt", { type: "text/plain" });
    useConversationStore.getState().addFiles([file]);

    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockResolvedValue({
      id: "conv-local-err",
      status: "READY",
      app_conversation_id: "conv-local-err",
      request: { initial_message: null, plugins: null },
    } as never);

    let rejectUpload!: (error: Error) => void;
    let capturedOnFileProgress:
      ((fileName: string, percent: number) => void) | undefined;
    mockSendMessageWithAttachments.mockImplementation(
      (options: {
        onFileProgress?: (fileName: string, percent: number) => void;
      }) => {
        capturedOnFileProgress = options.onFileProgress;
        return new Promise<SendMessageWithAttachmentsResult>((_, reject) => {
          rejectUpload = reject;
        });
      },
    );

    renderLauncher();
    const input = await screen.findByTestId("chat-input");
    input.textContent = "Read my notes";
    fireEvent.input(input);
    await userEvent.setup().click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(mockSendMessageWithAttachments).toHaveBeenCalledTimes(1),
    );
    act(() => {
      capturedOnFileProgress?.("notes.txt", 64);
    });
    expect(screen.getByTestId("upload-progress-notes.txt")).toHaveTextContent(
      "64%",
    );

    await act(async () => {
      rejectUpload(new Error("Upload timed out"));
    });

    await waitFor(() =>
      expect(screen.getByText("Upload timed out")).toBeInTheDocument(),
    );
    await waitFor(() =>
      expect(useConversationStore.getState().fileUploadProgress).toEqual({}),
    );
    expect(
      screen.queryByTestId("upload-progress-notes.txt"),
    ).not.toBeInTheDocument();
    expect(useConversationStore.getState().files).toEqual([file]);
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("restores the prompt when local conversation creation fails with attachments", async () => {
    const file = new File(["notes"], "notes.txt", { type: "text/plain" });
    useConversationStore.getState().addFiles([file]);

    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockRejectedValue(new Error("Server offline"));

    renderLauncher();
    const input = await screen.findByTestId("chat-input");
    input.textContent = "Read my notes";
    fireEvent.input(input);
    await userEvent.setup().click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(screen.getByText("Server offline")).toBeInTheDocument(),
    );
    await waitFor(() => expect(input).toHaveTextContent("Read my notes"));
    expect(useConversationStore.getState().files).toEqual([file]);
    expect(mockNavigate).not.toHaveBeenCalled();
  });
});
