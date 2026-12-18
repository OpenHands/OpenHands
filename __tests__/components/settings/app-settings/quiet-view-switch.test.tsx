import { beforeEach, describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QuietViewSwitch } from "#/components/features/settings/app-settings/quiet-view-switch";
import { QUIET_VIEW_STORAGE_KEY } from "#/components/conversation-events/chat/quiet-view-setting";

describe("QuietViewSwitch", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  it("is off by default and turns the quiet view on and off", async () => {
    const user = userEvent.setup();
    render(<QuietViewSwitch />);

    const toggle = screen.getByTestId("quiet-view-switch");
    expect(toggle).not.toBeChecked();

    await user.click(toggle);
    expect(toggle).toBeChecked();
    expect(window.localStorage.getItem(QUIET_VIEW_STORAGE_KEY)).toBe("true");

    await user.click(toggle);
    expect(toggle).not.toBeChecked();
    expect(window.localStorage.getItem(QUIET_VIEW_STORAGE_KEY)).toBe("false");
  });
});
