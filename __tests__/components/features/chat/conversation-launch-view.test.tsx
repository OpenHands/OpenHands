import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ConversationLaunchView } from "#/components/features/chat/conversation-launch-view";
import { NavigationProvider } from "#/context/navigation-context";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { useConversationLaunchStore } from "#/stores/conversation-launch-store";
import { useConversationStore } from "#/stores/conversation-store";
import { useGitLabRelayHandoffStore } from "#/stores/gitlab-relay-handoff-store";
import {
  clearAutomationFormSession,
  getAutomationFormSession,
  PENDING_AUTOMATION_SETUP_ID,
} from "#/api/automation-form-session";

vi.mock("#/components/features/chat/interactive-chat-box", () => ({
  InteractiveChatBox: () => <textarea disabled aria-label="Message" />,
}));

vi.mock(
  "#/components/features/conversation/conversation-main/conversation-main",
  () => ({
    ConversationMain: ({ children }: React.PropsWithChildren) => (
      <>{children}</>
    ),
  }),
);

const navigate = vi.fn();
function view(id: string, currentPath = `/conversations/${id}`) {
  return (
    <ActiveBackendProvider>
      <NavigationProvider
        value={{
          navigate,
          currentPath,
          conversationId: id,
          isNavigating: false,
        }}
      >
        <ConversationLaunchView launchId={id} />
      </NavigationProvider>
    </ActiveBackendProvider>
  );
}
function begin() {
  return useConversationLaunchStore.getState().begin({
    backendId: "cloud",
    orgId: "org-1",
    message: "Please investigate",
    files: [],
  });
}

beforeEach(() => {
  navigate.mockClear();
  useConversationLaunchStore.setState({ launches: {} });
  useGitLabRelayHandoffStore.setState({ intent: null });
  useConversationStore.getState().clearAllFiles();
  useConversationStore.getState().clearMessageToSend();
  clearAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
  setRegisteredBackends([
    {
      id: "cloud",
      name: "Cloud",
      host: "https://example.test",
      apiKey: "",
      kind: "cloud",
    },
  ]);
  setActiveSelection({ backendId: "cloud", orgId: "org-1" });
});
afterEach(() => {
  setRegisteredBackends([]);
});

describe("pending conversation navigation", () => {
  it("shows the prompt immediately and follows an accepted start only when the user returns", () => {
    const id = begin();
    const page = render(view(id));
    expect(screen.getByText("Please investigate")).toBeVisible();
    expect(screen.getByRole("textbox")).toBeDisabled();
    page.unmount();
    act(() =>
      useConversationLaunchStore
        .getState()
        .update(id, { targetId: "task-123" }),
    );
    expect(navigate).not.toHaveBeenCalled();
    render(view(id));
    expect(navigate).toHaveBeenCalledExactlyOnceWith(
      "/conversations/task-123",
      { replace: true },
    );
  });

  it("keeps a failed prompt and files available to edit", () => {
    const file = new File(["notes"], "notes.txt");
    const id = useConversationLaunchStore.getState().begin({
      backendId: "cloud",
      orgId: "org-1",
      message: "Read my notes",
      files: [file],
      attachments: {
        content: "Read my notes",
        files: [file],
        images: [],
        imagesMarkedUploadAsFile: [],
      },
    });
    const page = render(view(id));
    act(() =>
      useConversationLaunchStore
        .getState()
        .update(id, { error: "Cannot start" }),
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Cannot start");
    expect(screen.getByRole("textbox")).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "BUTTON$EDIT" }));
    expect(useConversationStore.getState().messageToSend).toMatchObject({
      text: "Read my notes",
      target: "home",
    });
    expect(useConversationStore.getState().files).toEqual([file]);
    expect(navigate).toHaveBeenCalledWith("/conversations");
    expect(screen.getByText("Read my notes")).toBeVisible();
    page.unmount();
    expect(useConversationLaunchStore.getState().launches[id]).toBeUndefined();
  });

  it("hands the launch's GitLab relay choice back to the home launcher on Edit", () => {
    const gitlabRelay = {
      scopeKey:
        '["cloud","org-1","gitlab","gitlab","42","group/private","main"]',
      access: "read" as const,
      gitProviderId: 7,
      rejected: true,
    };
    const id = useConversationLaunchStore.getState().begin({
      backendId: "cloud",
      orgId: "org-1",
      message: "Fix the build",
      files: [],
      gitlabRelay,
    });
    const page = render(view(id));
    act(() =>
      useConversationLaunchStore
        .getState()
        .update(id, { error: "The GitLab relay is not available." }),
    );
    expect(useGitLabRelayHandoffStore.getState().intent).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "BUTTON$EDIT" }));
    expect(useGitLabRelayHandoffStore.getState().intent).toEqual(gitlabRelay);
    expect(navigate).toHaveBeenCalledWith("/conversations");
    page.unmount();
    // The launch entry goes, the handoff stays for the remounted launcher.
    expect(useConversationLaunchStore.getState().launches[id]).toBeUndefined();
    expect(useGitLabRelayHandoffStore.getState().intent).toEqual(gitlabRelay);
  });

  it("does not yank focus to the new conversation when the user has already navigated away", () => {
    const id = begin();
    const { rerender } = render(view(id));
    // The user switches to another conversation in the sidebar while the
    // launch is still resolving. In the route tree this unmounts the launch
    // view; here we mirror that by repointing `currentPath` at the other
    // conversation before `targetId` lands.
    rerender(view(id, "/conversations/another-conversation"));
    act(() =>
      useConversationLaunchStore
        .getState()
        .update(id, { targetId: "task-123" }),
    );
    expect(navigate).not.toHaveBeenCalled();
  });

  it("restores the selected automation and unsaved form, not the message, when editing a failed start", () => {
    const draft = {
      kind: "plugin" as const,
      prompt: "Review PRs",
      editingAutomationId: "reviewer-123",
      form: { name: "Unsaved reviewer name", eventFilter: "repo == 'docs'" },
    };
    const id = useConversationLaunchStore.getState().begin({
      backendId: "cloud",
      orgId: "org-1",
      message: "Add docs reviews",
      files: [],
      automationSetupDraft: draft,
    });
    useConversationLaunchStore.getState().update(id, { error: "Cannot start" });
    render(view(id));

    fireEvent.click(screen.getByRole("button", { name: "BUTTON$EDIT" }));

    expect(getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)).toMatchObject(
      draft,
    );
    // The setup page asks for help from a button, so the message is not
    // left behind in the Home composer.
    expect(useConversationStore.getState().messageToSend?.text).not.toBe(
      "Add docs reviews",
    );
    expect(navigate).toHaveBeenCalledWith("/automations/setup");
  });

  it("does not reveal a pending prompt or redirect after switching organizations", () => {
    const id = begin();
    useConversationLaunchStore
      .getState()
      .update(id, { targetId: "task-private" });
    setActiveSelection({ backendId: "cloud", orgId: "org-2" });
    render(view(id));
    expect(screen.queryByText("Please investigate")).not.toBeInTheDocument();
    expect(navigate).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "COMMON$BACK" })).toBeVisible();
  });
});
