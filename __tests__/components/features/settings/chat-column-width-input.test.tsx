import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ChatColumnWidthInput } from "#/components/features/settings/app-settings/chat-column-width-input";
import { useChatColumnWidthStore } from "#/stores/chat-column-width-store";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string) => key,
  }),
}));

describe("ChatColumnWidthInput", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useChatColumnWidthStore.setState({ chatColumnWidth: "normal" });
  });

  it("shows the current width and saves a new selection without saving the form", async () => {
    const user = userEvent.setup();
    render(<ChatColumnWidthInput />);

    const input = screen.getByTestId("chat-column-width-input");
    expect(input).toHaveValue("CHAT_COLUMN_WIDTH$NORMAL");

    await user.click(input);
    await user.click(await screen.findByText("CHAT_COLUMN_WIDTH$WIDE"));

    expect(useChatColumnWidthStore.getState().chatColumnWidth).toBe("wide");
    expect(input).toHaveValue("CHAT_COLUMN_WIDTH$WIDE");
  });

  it("renders the saved width from a previous session", () => {
    useChatColumnWidthStore.getState().setChatColumnWidth("narrow");

    render(<ChatColumnWidthInput />);

    expect(screen.getByTestId("chat-column-width-input")).toHaveValue(
      "CHAT_COLUMN_WIDTH$NARROW",
    );
  });
});
