import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MacrosSubmenu } from "#/components/features/controls/macros-submenu";
import { useConversationStore } from "#/stores/conversation-store";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

describe("MacrosSubmenu", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useConversationStore.setState({ messageToSend: null, composerDraftText: "" });
  });

  it("fills the macro prompt into an empty composer", async () => {
    const user = userEvent.setup();
    render(<MacrosSubmenu onClose={() => {}} />);

    await user.click(screen.getByTestId("fix-readme-button"));

    expect(useConversationStore.getState().messageToSend?.text).toContain(
      "README",
    );
  });

  it("keeps a typed draft when a macro queues its prompt (#20814)", async () => {
    const user = userEvent.setup();
    useConversationStore.setState({
      messageToSend: null,
      composerDraftText: "Draft: also update the changelog.",
    });

    render(<MacrosSubmenu onClose={() => {}} />);

    await user.click(screen.getByTestId("fix-readme-button"));

    const text = useConversationStore.getState().messageToSend?.text ?? "";
    expect(text).toContain("README");
    expect(text).toContain("Draft: also update the changelog.");
  });
});
