import { describe, it, expect, vi } from "vitest";
import { act, fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { EditConversationTagsModal } from "#/components/features/conversation-panel/edit-conversation-tags-modal";

describe("EditConversationTagsModal", () => {
  it("renders the current user-facing tags as rows and hides reserved keys", () => {
    renderWithProviders(
      <EditConversationTagsModal
        tags={{
          origin: "slack",
          owner: "alice",
          acpserver: "claude-code",
          automationname: "Nightly Audit",
        }}
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );

    expect(screen.getByTestId("edit-tag-row-origin")).toBeInTheDocument();
    expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
    // Reserved/internal keys are untouchable — no row for them. Automation
    // provenance stays out too, so a user can't edit (or spoof) it.
    expect(
      screen.queryByTestId("edit-tag-row-acpserver"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("edit-tag-row-automationname"),
    ).not.toBeInTheDocument();
  });

  it("adds a new tag and confirms with the merged map preserving reserved tags", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ origin: "slack", acpserver: "claude-code" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "owner");
    await user.type(screen.getByTestId("new-tag-value-input"), "alice");
    await user.click(screen.getByTestId("add-tag-button"));

    expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();

    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenCalledWith({
      // The internal tag survives the replace-all PATCH untouched.
      acpserver: "claude-code",
      origin: "slack",
      owner: "alice",
    });
  });

  it("removes a tag row and omits it from the confirmed map", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ origin: "slack", owner: "alice" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.click(screen.getByTestId("remove-tag-owner"));

    expect(screen.queryByTestId("edit-tag-row-owner")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenCalledWith({ origin: "slack" });
  });

  it("blocks keys that violate the backend rule (lowercase alphanumeric only)", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "Bad Key!");
    await user.type(screen.getByTestId("new-tag-value-input"), "x");
    await user.click(screen.getByTestId("add-tag-button"));

    expect(screen.getByTestId("edit-tags-error")).toHaveTextContent(
      "CONVERSATION$TAG_KEY_INVALID",
    );
    expect(screen.queryByTestId("edit-tags-rows")).not.toBeInTheDocument();

    // Save does not paper over the rejected input by discarding it — the
    // error stands and the modal stays open until the key is fixed or cleared.
    await user.click(screen.getByTestId("confirm-button"));
    expect(onConfirm).not.toHaveBeenCalled();
    expect(screen.getByTestId("edit-tags-error")).toHaveTextContent(
      "CONVERSATION$TAG_KEY_INVALID",
    );

    await user.clear(screen.getByTestId("new-tag-key-input"));
    await user.clear(screen.getByTestId("new-tag-value-input"));
    await user.click(screen.getByTestId("confirm-button"));
    expect(onConfirm).toHaveBeenCalledWith({});
  });

  it("blocks reserved keys and over-long values", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );

    // Reserved key: allowed by the regex but untouchable by the user.
    await user.type(screen.getByTestId("new-tag-key-input"), "acpserver");
    await user.type(screen.getByTestId("new-tag-value-input"), "x");
    await user.click(screen.getByTestId("add-tag-button"));
    expect(screen.getByTestId("edit-tags-error")).toHaveTextContent(
      "CONVERSATION$TAG_KEY_RESERVED",
    );

    // Automation provenance keys are reserved too: a user-added
    // ``automationname`` would flip ``isAutomationConversation``.
    await user.clear(screen.getByTestId("new-tag-key-input"));
    await user.clear(screen.getByTestId("new-tag-value-input"));
    await user.type(screen.getByTestId("new-tag-key-input"), "automationname");
    await user.type(screen.getByTestId("new-tag-value-input"), "x");
    await user.click(screen.getByTestId("add-tag-button"));
    expect(screen.getByTestId("edit-tags-error")).toHaveTextContent(
      "CONVERSATION$TAG_KEY_RESERVED",
    );

    // Value over the 256-char backend cap.
    await user.clear(screen.getByTestId("new-tag-key-input"));
    await user.type(screen.getByTestId("new-tag-key-input"), "owner");
    await user.type(screen.getByTestId("new-tag-value-input"), "v".repeat(257));
    await user.click(screen.getByTestId("add-tag-button"));
    expect(screen.getByTestId("edit-tags-error")).toHaveTextContent(
      "CONVERSATION$TAG_VALUE_INVALID",
    );

    expect(screen.queryByTestId("edit-tags-rows")).not.toBeInTheDocument();
  });

  it("treats an empty value as a bare tag and renders just the key", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "work");
    await user.click(screen.getByTestId("add-tag-button"));

    const row = screen.getByTestId("edit-tag-row-work");
    expect(row).toHaveTextContent("work");
    expect(row).not.toHaveTextContent("=");

    await user.click(screen.getByTestId("confirm-button"));
    expect(onConfirm).toHaveBeenCalledWith({ work: "" });
  });

  it("lets a bare tag be removed (merge must not resurrect it)", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ work: "", acpserver: "claude-code" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    // The bare tag is listed alongside valued tags…
    expect(screen.getByTestId("edit-tag-row-work")).toBeInTheDocument();

    await user.click(screen.getByTestId("remove-tag-work"));
    await user.click(screen.getByTestId("confirm-button"));

    // …and its removal sticks — only the reserved tag is preserved.
    expect(onConfirm).toHaveBeenCalledWith({ acpserver: "claude-code" });
  });

  it("adds the tag when Enter is pressed in either input", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );

    // Enter in the value input.
    await user.type(screen.getByTestId("new-tag-key-input"), "owner");
    await user.type(screen.getByTestId("new-tag-value-input"), "alice{Enter}");
    expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
    // Focus returns to the key box for the next tag, not the value box.
    expect(screen.getByTestId("new-tag-key-input")).toHaveFocus();

    // Enter in the key input (bare tag).
    await user.type(screen.getByTestId("new-tag-key-input"), "work{Enter}");
    expect(screen.getByTestId("edit-tag-row-work")).toBeInTheDocument();
  });

  it("commits a typed-but-unadded tag when Save is pressed", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ acpserver: "claude-code" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    // Typing a tag and going straight for Save is the natural flow — Add is an
    // affordance for entering several, not a toll on entering one. Dropping
    // the pending row here loses work with no warning.
    await user.type(screen.getByTestId("new-tag-key-input"), "owner");
    await user.type(screen.getByTestId("new-tag-value-input"), "alice");
    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenCalledWith({
      acpserver: "claude-code",
      owner: "alice",
    });
  });

  it("commits a typed-but-unadded bare tag when Save is pressed", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "work");
    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenCalledWith({ work: "" });
  });

  it("blocks Save on an invalid pending tag instead of dropping it", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "My Project");
    await user.click(screen.getByTestId("confirm-button"));

    expect(screen.getByTestId("edit-tags-error")).toBeInTheDocument();
    expect(onConfirm).not.toHaveBeenCalled();
    // The typed text survives so it can be corrected.
    expect(screen.getByTestId("new-tag-key-input")).toHaveValue("My Project");
  });

  it("blocks Save when a value was typed without a key", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{}}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-value-input"), "alice");
    await user.click(screen.getByTestId("confirm-button"));

    expect(screen.getByTestId("edit-tags-error")).toBeInTheDocument();
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("saves normally when both inputs are empty", async () => {
    const user = userEvent.setup();
    const onConfirm = vi.fn();
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ origin: "slack" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenCalledWith({ origin: "slack" });
  });

  it("keeps the draft and the server's error when a save is rejected, then saves the repaired draft", async () => {
    const user = userEvent.setup();
    const onConfirm = vi
      .fn()
      .mockRejectedValueOnce(new Error("Tag key owner is not allowed"))
      .mockResolvedValueOnce(undefined);
    renderWithProviders(
      <EditConversationTagsModal
        tags={{ origin: "slack", acpserver: "claude-code" }}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
      />,
    );

    await user.type(screen.getByTestId("new-tag-key-input"), "owner");
    await user.type(screen.getByTestId("new-tag-value-input"), "alice");
    await user.click(screen.getByTestId("confirm-button"));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Tag key owner is not allowed",
    );
    // The rejected tag stays in the draft where the user can fix it.
    expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
    expect(screen.getByTestId("edit-tag-row-origin")).toBeInTheDocument();

    await user.click(screen.getByTestId("remove-tag-owner"));
    await user.type(screen.getByTestId("new-tag-key-input"), "team");
    await user.type(screen.getByTestId("new-tag-value-input"), "web");
    await user.click(screen.getByTestId("confirm-button"));

    expect(onConfirm).toHaveBeenLastCalledWith({
      acpserver: "claude-code",
      origin: "slack",
      team: "web",
    });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  describe("while a save is pending", () => {
    const deferredSave = () => {
      let reject: (error: Error) => void = () => {};
      const onConfirm = vi
        .fn()
        .mockImplementationOnce(
          () =>
            new Promise<void>((_resolve, rejectSave) => {
              reject = rejectSave;
            }),
        )
        .mockResolvedValueOnce(undefined);
      return { onConfirm, reject: (error: Error) => reject(error) };
    };

    const startPendingSave = async (
      onConfirm: ReturnType<typeof deferredSave>["onConfirm"],
    ) => {
      const user = userEvent.setup();
      const onCancel = vi.fn();
      renderWithProviders(
        <EditConversationTagsModal
          tags={{ origin: "slack", acpserver: "claude-code" }}
          onConfirm={onConfirm}
          onCancel={onCancel}
        />,
      );
      await user.type(screen.getByTestId("new-tag-key-input"), "owner");
      await user.type(screen.getByTestId("new-tag-value-input"), "alice");
      await user.click(screen.getByTestId("confirm-button"));
      expect(screen.getByTestId("confirm-button")).toBeDisabled();
      return { user, onCancel };
    };

    it("disables the tag inputs, Add and row removal, including from the keyboard, until a rejection restores them", async () => {
      const save = deferredSave();
      const { user } = await startPendingSave(save.onConfirm);
      const keyInput = screen.getByTestId("new-tag-key-input");
      const valueInput = screen.getByTestId("new-tag-value-input");

      expect(keyInput).toBeDisabled();
      expect(valueInput).toBeDisabled();
      expect(screen.getByTestId("add-tag-button")).toBeDisabled();
      expect(screen.getByTestId("remove-tag-owner")).toBeDisabled();
      expect(screen.getByTestId("remove-tag-origin")).toBeDisabled();

      await user.type(keyInput, "team");
      // Enter reaches the input's handler even while it is disabled; without
      // the guard, Add would run and report the empty key as invalid.
      fireEvent.keyDown(keyInput, { key: "Enter" });
      fireEvent.keyDown(valueInput, { key: "Enter" });
      fireEvent.click(screen.getByTestId("add-tag-button"));
      fireEvent.click(screen.getByTestId("remove-tag-owner"));
      fireEvent.click(screen.getByTestId("confirm-button"));

      expect(keyInput).toHaveValue("");
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(screen.queryByTestId("edit-tag-row-team")).not.toBeInTheDocument();
      expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
      expect(save.onConfirm).toHaveBeenCalledTimes(1);

      await act(async () => {
        save.reject(new Error("Tag key owner is not allowed"));
      });

      expect(screen.getByRole("alert")).toHaveTextContent(
        "Tag key owner is not allowed",
      );
      expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
      expect(screen.getByTestId("edit-tag-row-origin")).toBeInTheDocument();
      expect(keyInput).toBeEnabled();
      expect(valueInput).toBeEnabled();
      expect(screen.getByTestId("add-tag-button")).toBeEnabled();
      expect(screen.getByTestId("remove-tag-owner")).toBeEnabled();
      expect(screen.getByTestId("confirm-button")).toBeEnabled();

      await user.click(screen.getByTestId("remove-tag-owner"));
      await user.type(keyInput, "team{Enter}");
      expect(screen.getByTestId("edit-tag-row-team")).toBeInTheDocument();
      await user.click(screen.getByTestId("confirm-button"));

      expect(save.onConfirm).toHaveBeenCalledTimes(2);
      expect(save.onConfirm).toHaveBeenLastCalledWith({
        acpserver: "claude-code",
        origin: "slack",
        team: "",
      });
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    });

    it("ignores Cancel, backdrop and Escape until a rejection is shown, then retries and dismisses again", async () => {
      const save = deferredSave();
      const { user, onCancel } = await startPendingSave(save.onConfirm);
      const backdrop = document.querySelector(".bg-black.opacity-60");
      expect(backdrop).toBeInTheDocument();

      expect(screen.getByTestId("cancel-button")).toBeDisabled();
      fireEvent.click(screen.getByTestId("cancel-button"));
      await user.click(backdrop!);
      await user.keyboard("{Escape}");

      expect(onCancel).not.toHaveBeenCalled();

      await act(async () => {
        save.reject(new Error("Tag key owner is not allowed"));
      });

      expect(screen.getByRole("alert")).toHaveTextContent(
        "Tag key owner is not allowed",
      );
      expect(screen.getByTestId("edit-tag-row-owner")).toBeInTheDocument();
      expect(onCancel).not.toHaveBeenCalled();

      await user.click(screen.getByTestId("confirm-button"));

      expect(save.onConfirm).toHaveBeenCalledTimes(2);
      expect(save.onConfirm).toHaveBeenLastCalledWith({
        acpserver: "claude-code",
        origin: "slack",
        owner: "alice",
      });
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
      expect(screen.getByTestId("cancel-button")).toBeEnabled();

      await user.click(screen.getByTestId("cancel-button"));

      expect(onCancel).toHaveBeenCalledTimes(1);
    });
  });
});
