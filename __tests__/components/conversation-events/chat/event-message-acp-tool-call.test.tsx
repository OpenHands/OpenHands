import { describe, expect, it, vi, beforeEach } from "vitest";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { EventMessage } from "#/components/conversation-events/chat/event-message";
import { useAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import { ACPToolCallEvent } from "#/types/agent-server/core/events/acp-tool-call-event";

vi.mock("#/hooks/query/use-config", () => ({
  useConfig: () => ({ data: { APP_MODE: "local" } }),
}));
vi.mock("#/hooks/use-agent-state");
vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: "test-conversation-id" }),
  useConversationId: () => ({ conversationId: "test-conversation-id" }),
}));

const PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const PNG_DATA_URI = `data:image/png;base64,${PNG_BASE64}`;

const makeEvent = (
  overrides: Partial<ACPToolCallEvent> = {},
): ACPToolCallEvent => ({
  kind: "ACPToolCallEvent",
  id: "evt-1",
  timestamp: "2026-04-16T19:32:29.828069",
  source: "agent",
  tool_call_id: "toolu_123",
  title: "gh pr diff 490",
  tool_kind: "execute",
  status: "completed",
  raw_input: { command: "gh pr diff 490" },
  raw_output: "diff output here",
  content: null,
  is_error: false,
  ...overrides,
});

describe("EventMessage - ACPToolCallEvent dispatch", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.INIT,
      executionStatus: null,
    });
  });

  it("renders an ACP card through the same GenericEventMessage wrapper as observations", () => {
    renderWithProviders(
      <EventMessage
        event={makeEvent()}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    // The test-utils i18n instance doesn't load the real translation bundle,
    // so createTitleFromKey falls back to the key literal. Assert on the
    // key — the integration case (rendered string) is covered by a Storybook
    // story + manual verification listed in the PR description.
    expect(screen.getByText("ACTION_MESSAGE$ACP_RUN")).toBeInTheDocument();
  });

  it("shows the command event's recorded timestamp on hover", async () => {
    const user = userEvent.setup();
    const event = makeEvent();

    renderWithProviders(
      <EventMessage
        event={event}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    const title = screen.getByTestId("generic-event-message-title");
    await user.hover(title);

    const tooltip = await screen.findByRole("tooltip");
    expect(tooltip.querySelector("time")).toHaveAttribute(
      "datetime",
      event.timestamp,
    );
  });

  it("shows the timestamp when the existing expand control receives focus", async () => {
    const user = userEvent.setup();
    const event = makeEvent();

    renderWithProviders(
      <EventMessage
        event={event}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.tab();
    expect(screen.getByRole("button", { name: "BUTTON$EXPAND" })).toHaveFocus();
    expect(
      (await screen.findByRole("tooltip")).querySelector("time"),
    ).toHaveAttribute("datetime", event.timestamp);
  });

  it("does not show a success icon for completed tool calls", () => {
    renderWithProviders(
      <EventMessage
        event={makeEvent()}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    expect(screen.queryByTestId("status-icon")).not.toBeInTheDocument();
  });

  it("omits the status icon while a call is in progress", () => {
    renderWithProviders(
      <EventMessage
        event={makeEvent({ status: "in_progress", raw_output: null })}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    // getACPToolCallResult returns undefined for in_progress, so
    // SuccessIndicator renders no icon.
    expect(screen.queryByTestId("status-icon")).not.toBeInTheDocument();
  });

  it("expands details on click and shows the Command: + Output: blocks", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EventMessage
        event={makeEvent()}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));

    // Markdown renderer wraps code blocks but the plain text survives.
    expect(screen.getByText(/gh pr diff 490/)).toBeInTheDocument();
    expect(screen.getByText(/diff output here/)).toBeInTheDocument();
    expect(screen.queryByTestId("image-preview")).not.toBeInTheDocument();
  });

  it("shows the diff from content instead of the model-facing raw_output for an edit", async () => {
    const user = userEvent.setup();
    const { container } = renderWithProviders(
      <EventMessage
        event={makeEvent({
          title: "Edit demo.py",
          tool_kind: "edit",
          raw_input: {
            file_path: "/workspace/demo.py",
            old_string: "port = 3000",
            new_string: "port = 8080",
          },
          raw_output:
            "The file /workspace/demo.py has been updated successfully. (file state is current in your context — no need to Read it back)",
          content: [
            {
              type: "diff",
              path: "/workspace/demo.py",
              old_text: "port = 3000",
              new_text: "port = 8080",
            },
          ],
        })}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));

    // The diff is syntax-highlighted, which splits each line across token
    // spans, so assert on the rendered text rather than a single element.
    expect(container).toHaveTextContent(
      "/workspace/demo.py - port = 3000 + port = 8080",
    );
    expect(container).not.toHaveTextContent("no need to Read it back");
  });

  it("dismisses the timestamp when details are expanded with a pointer", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EventMessage
        event={makeEvent()}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    const title = screen.getByTestId("generic-event-message-title");
    await user.hover(title);
    expect(await screen.findByRole("tooltip")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();

    await user.hover(screen.getByText(/diff output here/));
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
  });

  it("renders mixed text and snake_case image blocks and opens/closes the full-size lightbox", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EventMessage
        event={makeEvent({
          title: "Read desktop-screenshot.png",
          tool_kind: "read",
          raw_input: null,
          raw_output: null,
          content: [
            {
              type: "content",
              content: {
                type: "text",
                text: "Captured 1920x1080 desktop screenshot",
              },
            },
            {
              type: "content",
              content: {
                type: "image",
                mime_type: "image/png",
                data: PNG_BASE64,
              },
            },
          ],
        })}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));

    expect(
      screen.getByText(/Captured 1920x1080 desktop screenshot/),
    ).toBeInTheDocument();
    const preview = screen.getByTestId("image-preview");
    expect(within(preview).getByRole("img")).toHaveAttribute(
      "src",
      PNG_DATA_URI,
    );
    expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("expand-image-button"));
    const lightbox = screen.getByTestId("image-lightbox");
    expect(within(lightbox).getByRole("img")).toHaveAttribute(
      "src",
      PNG_DATA_URI,
    );

    await user.click(screen.getByTestId("image-lightbox-close"));
    expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("expand-image-button"));
    expect(screen.getByTestId("image-lightbox")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();
  });

  it("renders image-only output and accepts ACP wire camelCase mimeType", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EventMessage
        event={makeEvent({
          title: "Read desktop-screenshot.png",
          tool_kind: "read",
          raw_input: null,
          raw_output: null,
          content: [
            {
              type: "content",
              content: {
                type: "image",
                mimeType: "image/png",
                data: PNG_BASE64,
              },
            },
          ],
        })}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));

    const preview = screen.getByTestId("image-preview");
    expect(within(preview).getByRole("img")).toHaveAttribute(
      "src",
      PNG_DATA_URI,
    );
    expect(
      screen.queryByText(/OBSERVATION\$COMMAND_NO_OUTPUT/),
    ).not.toBeInTheDocument();
  });

  it("skips malformed or unusable image blocks without hiding remaining text and diff output", async () => {
    const user = userEvent.setup();
    const { container } = renderWithProviders(
      <EventMessage
        event={makeEvent({
          title: "Edit and inspect app.ts",
          tool_kind: "edit",
          raw_input: null,
          raw_output: null,
          content: [
            {
              type: "content",
              content: null,
            },
            {
              type: "content",
              content: "not-an-object",
            },
            {
              type: "content",
              content: { type: "image", mime_type: "image/png", data: "   " },
            },
            {
              type: "content",
              content: { type: "image", data: PNG_BASE64 },
            },
            {
              type: "content",
              content: {
                type: "image",
                mime_type: "text/html",
                data: "PGgxPg==",
              },
            },
            {
              type: "diff",
              path: "/workspace/app.ts",
              old_text: "const ok = false;",
              new_text: "const ok = true;",
            },
            {
              type: "content",
              content: { type: "text", text: "Updated app.ts cleanly" },
            },
          ],
        })}
        isLastMessage={false}
        isInLast10Actions={false}
      />,
    );

    await user.click(screen.getByRole("button", { name: "BUTTON$EXPAND" }));

    expect(screen.queryByTestId("image-preview")).not.toBeInTheDocument();
    expect(container).toHaveTextContent(
      "/workspace/app.ts - const ok = false; + const ok = true;",
    );
    expect(screen.getByText(/Updated app\.ts cleanly/)).toBeInTheDocument();
  });
});
