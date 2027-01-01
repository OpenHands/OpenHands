import {
  act,
  render,
  screen,
  waitFor,
  fireEvent,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, afterEach } from "vitest";
import util from "util";
import { ChatMessage } from "#/components/features/chat/chat-message";
import { RowExpansionContext } from "#/components/features/chat/row-expansion-context";
import { ImagePreview } from "#/components/features/images/image-preview";
import { UserAvatar } from "#/components/features/sidebar/user-avatar";
import { Suggestions } from "#/components/features/suggestions/suggestions";
import { I18nKey } from "#/i18n/declaration";
import { useMessageExpansionStore } from "#/stores/message-expansion-store";

describe("ChatMessage", () => {
  it.each(["user", "agent"] as const)(
    "shows the exact timestamp from the %s message's relative label",
    async (type) => {
      const user = userEvent.setup();
      const timestamp = new Date(Date.now() - 30 * 60_000).toISOString();
      const expected = new Date(timestamp).toLocaleString("en", {
        dateStyle: "medium",
        timeStyle: "short",
      });
      render(<ChatMessage type={type} message="Hello" timestamp={timestamp} />);
      await user.hover(screen.getByTestId(`${type}-message`));
      expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
      const label = screen.getByRole("button", { name: expected });
      expect(label).toHaveTextContent("30 minutes ago");
      await user.hover(label);
      expect(await screen.findByRole("tooltip")).toHaveTextContent(expected);
    },
  );

  it("refreshes a visible relative label and catches up when hovered again", () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date("2026-11-02T12:00:00Z"));
      render(
        <ChatMessage
          type="agent"
          message="Hello"
          timestamp="2026-11-02T11:30:00Z"
        />,
      );
      const message = screen.getByTestId("agent-message");
      fireEvent.mouseEnter(message);
      expect(screen.getByTestId("message-timestamp")).toHaveTextContent(
        "30 minutes ago",
      );
      act(() => {
        vi.advanceTimersByTime(60_000);
      });
      expect(screen.getByTestId("message-timestamp")).toHaveTextContent(
        "31 minutes ago",
      );
      fireEvent.mouseLeave(message);
      act(() => {
        vi.advanceTimersByTime(3_600_000);
      });
      fireEvent.mouseEnter(message);
      expect(screen.getByTestId("message-timestamp")).toHaveTextContent(
        "1 hour ago",
      );
    } finally {
      vi.useRealTimers();
    }
  });

  it("makes the exact timestamp available to keyboard focus", async () => {
    const timestamp = "2026-04-16T19:32:29.828Z";
    const expected = new Date(timestamp).toLocaleString("en", {
      dateStyle: "medium",
      timeStyle: "short",
    });
    render(<ChatMessage type="agent" message="Hello" timestamp={timestamp} />);
    const button = screen.getByRole("button", { name: expected });
    await userEvent.setup().tab();
    expect(button).toHaveFocus();
    expect(await screen.findByRole("tooltip")).toHaveTextContent(expected);
  });

  it.each([undefined, "not-a-date"])(
    "does not fabricate a timestamp for %s",
    (timestamp) => {
      render(<ChatMessage type="user" message="Hello" timestamp={timestamp} />);
      expect(screen.queryByTestId("message-timestamp")).not.toBeInTheDocument();
    },
  );

  it.each(["sending", "error"] as const)(
    "keeps the timestamp out of %s feedback",
    (pendingStatus) => {
      render(
        <ChatMessage
          type="user"
          message="Hello"
          timestamp="2026-11-02T11:30:00Z"
          pendingStatus={pendingStatus}
        />,
      );
      fireEvent.mouseEnter(screen.getByTestId("user-message"));
      expect(screen.queryByTestId("message-timestamp")).not.toBeInTheDocument();
      expect(
        screen.getByTestId(
          pendingStatus === "error"
            ? "chat-message-error"
            : "chat-message-sending",
        ),
      ).toBeInTheDocument();
    },
  );

  it("does not update the parent while measuring user-message truncation", async () => {
    // Regression test for the React warning:
    //   "Cannot update a component (`ChatMessage`) while rendering a different
    //    component (`UserMessageBody`)"
    // The bug: UserMessageBody notified the parent (ChatMessage's
    // setIsTruncatable) from inside its own render-phase state updater, which
    // updates the parent while the child is rendering.
    //
    // Two conditions are needed to make the warning observable here — they are
    // present in a real browser but hidden by the default test setup:
    //   1. A ResizeObserver that actually fires its callback. The shared mock's
    //      `observe` is a no-op, so truncation is only ever measured once and
    //      React's eager-state bailout swallows the render-phase update.
    //   2. A measured height that changes between measurements. We model the
    //      realistic settling: the content overflows on first measure, then
    //      shrinks once `line-clamp` is applied. The second (render-phase)
    //      measurement therefore produces a real state transition, defeating
    //      the eager-state bailout so the buggy parent update actually runs.
    class FiringResizeObserver {
      private cb: ResizeObserverCallback;

      constructor(cb: ResizeObserverCallback) {
        this.cb = cb;
      }

      // The real ResizeObserver invokes the callback once shortly after observe.
      observe = () => this.cb([], this as unknown as ResizeObserver);

      unobserve = () => {};

      disconnect = () => {};
    }

    let measurements = 0;
    const originalScrollHeight = Object.getOwnPropertyDescriptor(
      HTMLElement.prototype,
      "scrollHeight",
    );
    Object.defineProperty(HTMLElement.prototype, "scrollHeight", {
      configurable: true,
      get() {
        measurements += 1;
        // Overflow on the first measure (truncatable), shrink afterwards.
        return measurements <= 1 ? 1000 : 0;
      },
    });

    const previousResizeObserver = globalThis.ResizeObserver;
    globalThis.ResizeObserver =
      FiringResizeObserver as unknown as typeof ResizeObserver;

    const consoleError = vi
      .spyOn(console, "error")
      .mockImplementation(() => {});
    // No newlines and below the length threshold, so truncation depends only
    // on the measured height rather than length / newline heuristics.
    const message = "word ".repeat(20).trim();

    try {
      render(<ChatMessage type="user" message={message} />);

      await waitFor(() => {
        expect(screen.getByTestId("user-message")).toBeInTheDocument();
      });

      // Guard against the test becoming vacuous: truncation must have been
      // measured more than once for the render-phase update to be reachable.
      expect(measurements).toBeGreaterThan(1);

      const renderPhaseWarning = consoleError.mock.calls.find((args) =>
        util
          .format(...(args as [unknown, ...unknown[]]))
          .includes(
            "Cannot update a component (`ChatMessage`) while rendering a different component (`UserMessageBody`)",
          ),
      );
      expect(renderPhaseWarning).toBeUndefined();
    } finally {
      consoleError.mockRestore();
      globalThis.ResizeObserver = previousResizeObserver;
      if (originalScrollHeight) {
        Object.defineProperty(
          HTMLElement.prototype,
          "scrollHeight",
          originalScrollHeight,
        );
      } else {
        // @ts-expect-error -- remove our override to restore the jsdom default
        delete HTMLElement.prototype.scrollHeight;
      }
    }
  });

  it("should render a user message", () => {
    render(<ChatMessage type="user" message="Hello, World!" />);
    expect(screen.getByTestId("user-message")).toBeInTheDocument();
    expect(screen.getByText("Hello, World!")).toBeInTheDocument();
  });

  it("does not leave a truncation entry behind when a streamed message changes", () => {
    // Inside the virtualized list the row's "view more" state is persisted by
    // row key. A streamed reply's text changes on every reveal tick, and the
    // reset must clear the entry rather than write `false` — otherwise every
    // streaming message leaves a meaningless `false` entry in the store.
    useMessageExpansionStore.setState({ expanded: {} });
    const rowKey = "single-row";
    const renderInRow = (message: string) => (
      <RowExpansionContext.Provider value={rowKey}>
        <ChatMessage type="agent" message={message} isStreaming />
      </RowExpansionContext.Provider>
    );
    const { rerender } = render(renderInRow("first"));

    rerender(renderInRow("first second"));

    expect(useMessageExpansionStore.getState().expanded).toEqual({});
  });

  it("blends wide-table fades into the user bubble, not the page", () => {
    render(<ChatMessage type="user" message="Hello" />);
    // The bubble sets the fade colour its Markdown tables inherit.
    expect(screen.getByTestId("user-message")).toHaveClass(
      "bg-tertiary",
      "scroll-fade-tertiary",
    );
  });

  it("leaves agent replies on the page fade colour", () => {
    render(<ChatMessage type="agent" message="Hello" />);
    expect(screen.getByTestId("agent-message")).not.toHaveClass(
      "scroll-fade-tertiary",
    );
  });

  it("should support code syntax highlighting", () => {
    const code = "```js\nconsole.log('Hello, World!')\n```";
    render(<ChatMessage type="user" message={code} />);

    // SyntaxHighlighter breaks the code blocks into "tokens"
    expect(screen.getByText("console")).toBeInTheDocument();
    expect(screen.getByText("log")).toBeInTheDocument();
    expect(screen.getByText("'Hello, World!'")).toBeInTheDocument();
  });

  it("should render the copy to clipboard button when the user hovers over the message", async () => {
    const user = userEvent.setup();
    render(<ChatMessage type="user" message="Hello, World!" />);
    const message = screen.getByText("Hello, World!");

    expect(screen.getByTestId("copy-to-clipboard")).not.toBeVisible();

    await user.hover(message);

    expect(screen.getByTestId("copy-to-clipboard")).toBeVisible();
  });

  it.each(["user", "agent"] as const)(
    "keeps the %s message's hover actions inside the bubble below md",
    async (type) => {
      const user = userEvent.setup();
      render(<ChatMessage type={type} message="Hello" />);
      await user.hover(screen.getByTestId(`${type}-message`));
      const actions = screen.getByTestId("chat-message-actions");
      // The chat column has no side padding below md and clips overflow, so a
      // negative right offset there cuts the Copy button off (390px phones).
      expect(actions).toHaveClass("right-0", "md:-right-2.5");
      expect(actions).not.toHaveClass("-right-2.5");
    },
  );

  it("should copy content to clipboard", async () => {
    const user = userEvent.setup();
    render(<ChatMessage type="user" message="Hello, World!" />);
    const copyToClipboardButton = screen.getByTestId("copy-to-clipboard");

    await user.click(copyToClipboardButton);

    await waitFor(() =>
      expect(navigator.clipboard.readText()).resolves.toBe("Hello, World!"),
    );
  });

  it("should render a component passed as a prop", () => {
    function Component() {
      return <div data-testid="custom-component">Custom Component</div>;
    }
    render(
      <ChatMessage type="user" message="Hello, World">
        <Component />
      </ChatMessage>,
    );
    expect(screen.getByTestId("custom-component")).toBeInTheDocument();
  });

  it("should apply correct styles to inline code", () => {
    render(
      <ChatMessage type="agent" message="Here is some `inline code` text" />,
    );
    const codeElement = screen.getByText("inline code");

    expect(codeElement.tagName.toLowerCase()).toBe("code");
    expect(codeElement.closest("article")).not.toBeNull();
  });

  it.each([undefined, "sending", "error"] as const)(
    "keeps long user messages expandable with status %s",
    async (pendingStatus) => {
      const longMessage = `${"Here's a long message. ".repeat(40)}`.trim();
      render(
        <ChatMessage
          type="user"
          message={longMessage}
          pendingStatus={pendingStatus}
        />,
      );

      expect(
        screen.getByText(longMessage).closest(".line-clamp-5"),
      ).not.toBeNull();
      expect(
        screen.getByTestId("chat-message-truncation-gradient"),
      ).toBeInTheDocument();
      expect(screen.getByTestId("chat-message-view-more")).toHaveClass(
        "opacity-0",
      );

      fireEvent.mouseEnter(screen.getByTestId("user-message"));
      expect(screen.getByTestId("chat-message-view-more")).toHaveClass(
        "opacity-100",
      );

      fireEvent.click(screen.getByTestId("chat-message-expand"));
      expect(
        screen.queryByTestId("chat-message-truncation-gradient"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("chat-message-view-more"),
      ).not.toBeInTheDocument();
    },
  );

  it("shows a stop control for a sending user message and calls onStop when clicked", () => {
    const onStop = vi.fn();
    render(
      <ChatMessage
        type="user"
        message="Working on it"
        pendingStatus="sending"
        onStop={onStop}
      />,
    );

    expect(screen.getByTestId("chat-message-sending")).toBeInTheDocument();
    const stopButton = screen.getByTestId("chat-message-stop");

    // The stop control only becomes interactive once the bubble is hovered.
    fireEvent.mouseEnter(screen.getByTestId("user-message"));
    fireEvent.click(stopButton);

    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("shows retry and dismiss controls for a failed user message", async () => {
    const onRetry = vi.fn();
    const onDismiss = vi.fn();
    render(
      <ChatMessage
        type="user"
        message="Failed to deliver"
        pendingStatus="error"
        onRetry={onRetry}
        onDismiss={onDismiss}
      />,
    );

    expect(screen.getByTestId("chat-message-error")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("chat-message-retry"));
    fireEvent.click(screen.getByTestId("chat-message-dismiss"));

    expect(onRetry).toHaveBeenCalledTimes(1);
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("renders pendingErrorLabel when provided and falls back when omitted or empty", () => {
    const { rerender } = render(
      <ChatMessage
        type="user"
        message="Failed to deliver"
        pendingStatus="error"
        pendingErrorLabel="Failed to resume sandbox"
      />,
    );

    const errorAlert = screen.getByTestId("chat-message-error");
    expect(errorAlert).toHaveTextContent("Failed to resume sandbox");
    expect(errorAlert).not.toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );

    rerender(
      <ChatMessage
        type="user"
        message="Failed to deliver"
        pendingStatus="error"
      />,
    );
    expect(screen.getByTestId("chat-message-error")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );

    rerender(
      <ChatMessage
        type="user"
        message="Failed to deliver"
        pendingStatus="error"
        pendingErrorLabel=""
      />,
    );
    expect(screen.getByTestId("chat-message-error")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED,
    );
  });

  it("renders a literal angle-bracket user message as visible text", () => {
    // Regression: user messages were rendered with raw-HTML parsing enabled,
    // so a message like "<something>" was parsed as an unknown HTML tag and
    // dropped by rehype-sanitize — leaving an empty bubble that looked like
    // nothing was sent. User input must render literally.
    const { container } = render(
      <ChatMessage type="user" message="<something>" />,
    );

    expect(screen.getByTestId("user-message")).toBeInTheDocument();
    // The angle-bracket text must survive verbatim...
    expect(container.textContent).toContain("<something>");
    // ...and must NOT have been parsed into an element.
    expect(container.querySelector("something")).toBeNull();
  });

  it("renders literal angle-bracket text in a sending user message", () => {
    const { container } = render(
      <ChatMessage type="user" message="<something>" pendingStatus="sending" />,
    );

    expect(container.textContent).toContain("<something>");
    expect(container.querySelector("something")).toBeNull();
  });

  it("still parses inline HTML for agent messages", () => {
    // The fix is scoped to user input: agent output keeps raw-HTML parsing so
    // allowed inline tags (badges, <mark>, <details>, …) continue to render.
    const { container } = render(
      <ChatMessage type="agent" message="Hello <mark>world</mark>" />,
    );

    expect(container.querySelector("mark")?.textContent).toBe("world");
  });
});

describe("image-preview", () => {
  const SRC = "https://example.com/image.jpg";

  describe("ImagePreview", () => {
    it("should render an image", () => {
      render(<ImagePreview src={SRC} onRemove={vi.fn} />);

      expect(screen.getByTestId("image-preview")).toBeInTheDocument();
      expect(screen.getByRole("img")).toHaveAttribute("src", SRC);
    });

    it("should call onRemove when the close button is clicked", async () => {
      const user = userEvent.setup();
      const onRemoveMock = vi.fn();
      render(<ImagePreview src={SRC} onRemove={onRemoveMock} />);

      await user.click(
        screen.getByRole("button", { name: "BUTTON$REMOVE_IMAGE" }),
      );

      expect(onRemoveMock).toHaveBeenCalledOnce();
    });

    it("should not display the close button when onRemove is not provided", () => {
      render(<ImagePreview src={SRC} />);

      expect(
        screen.queryByRole("button", { name: "BUTTON$REMOVE_IMAGE" }),
      ).not.toBeInTheDocument();
    });

    it("should not open the lightbox until the thumbnail is clicked", () => {
      render(<ImagePreview src={SRC} />);

      expect(screen.getByTestId("expand-image-button")).toBeInTheDocument();
      expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();
    });

    it("should open a full-size lightbox when the thumbnail is clicked", async () => {
      const user = userEvent.setup();
      render(<ImagePreview src={SRC} />);

      await user.click(screen.getByTestId("expand-image-button"));

      const lightbox = screen.getByTestId("image-lightbox");
      expect(lightbox).toBeInTheDocument();
      // The full-size image renders the same source as the thumbnail — the
      // thumbnail is only a CSS downscale, so no refetch is needed.
      expect(within(lightbox).getByRole("img")).toHaveAttribute("src", SRC);
    });

    it("should keep the lightbox out of the remove flow", async () => {
      const user = userEvent.setup();
      const onRemoveMock = vi.fn();
      render(<ImagePreview src={SRC} onRemove={onRemoveMock} />);

      await user.click(
        screen.getByRole("button", { name: "BUTTON$REMOVE_IMAGE" }),
      );

      expect(onRemoveMock).toHaveBeenCalledOnce();
      expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();
    });

    it("should close the lightbox via its close button", async () => {
      const user = userEvent.setup();
      render(<ImagePreview src={SRC} />);

      await user.click(screen.getByTestId("expand-image-button"));
      await user.click(screen.getByTestId("image-lightbox-close"));

      expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();
    });

    it("should close the lightbox when Escape is pressed", async () => {
      const user = userEvent.setup();
      render(<ImagePreview src={SRC} />);

      await user.click(screen.getByTestId("expand-image-button"));
      await user.keyboard("{Escape}");

      expect(screen.queryByTestId("image-lightbox")).not.toBeInTheDocument();
    });
  });
});

describe("Suggestions", () => {
  const firstSuggestion = {
    label: "first-suggestion",
    value: "value-of-first-suggestion",
  };
  const secondSuggestion = {
    label: "second-suggestion",
    value: "value-of-second-suggestion",
  };
  const suggestions = [firstSuggestion, secondSuggestion];

  const onSuggestionClickMock = vi.fn();

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("should render suggestions", () => {
    render(
      <Suggestions
        suggestions={suggestions}
        onSuggestionClick={onSuggestionClickMock}
      />,
    );

    expect(screen.getByTestId("suggestions")).toBeInTheDocument();
    const suggestionElements = screen.getAllByTestId("suggestion");

    expect(suggestionElements).toHaveLength(2);
    expect(suggestionElements[0]).toHaveTextContent("first-suggestion");
    expect(suggestionElements[1]).toHaveTextContent("second-suggestion");
  });

  it("should call onSuggestionClick when clicking a suggestion", async () => {
    const user = userEvent.setup();
    render(
      <Suggestions
        suggestions={suggestions}
        onSuggestionClick={onSuggestionClickMock}
      />,
    );

    const suggestionElements = screen.getAllByTestId("suggestion");

    await user.click(suggestionElements[0]);
    expect(onSuggestionClickMock).toHaveBeenCalledWith(
      "value-of-first-suggestion",
    );

    await user.click(suggestionElements[1]);
    expect(onSuggestionClickMock).toHaveBeenCalledWith(
      "value-of-second-suggestion",
    );
  });
});

describe("UserAvatar", () => {
  it("(default) should render the placeholder avatar when the user is logged out", () => {
    render(<UserAvatar />);
    expect(screen.getByTestId("user-avatar")).toBeInTheDocument();
    expect(
      screen.getByLabelText("USER$AVATAR_PLACEHOLDER"),
    ).toBeInTheDocument();
  });

  it("should display the user's avatar when available", () => {
    render(<UserAvatar avatarUrl="https://example.com/avatar.png" />);

    expect(screen.getByAltText("AVATAR$ALT_TEXT")).toBeInTheDocument();
    expect(
      screen.queryByLabelText("USER$AVATAR_PLACEHOLDER"),
    ).not.toBeInTheDocument();
  });

  it("should display a loading spinner instead of an avatar when isLoading is true", () => {
    const { rerender } = render(<UserAvatar />);
    expect(screen.queryByTestId("loading-spinner")).not.toBeInTheDocument();
    expect(
      screen.getByLabelText("USER$AVATAR_PLACEHOLDER"),
    ).toBeInTheDocument();

    rerender(<UserAvatar isLoading />);
    expect(screen.getByTestId("loading-spinner")).toBeInTheDocument();
    expect(
      screen.queryByLabelText("USER$AVATAR_PLACEHOLDER"),
    ).not.toBeInTheDocument();

    rerender(
      <UserAvatar avatarUrl="https://example.com/avatar.png" isLoading />,
    );
    expect(screen.getByTestId("loading-spinner")).toBeInTheDocument();
    expect(screen.queryByAltText("AVATAR$ALT_TEXT")).not.toBeInTheDocument();
  });
});
