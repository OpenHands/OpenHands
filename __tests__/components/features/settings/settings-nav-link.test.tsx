import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { NavigationProvider } from "#/context/navigation-context";
import { SettingsNavLink } from "#/components/features/settings/settings-nav-link";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: () => "Application settings" }),
}));

describe("SettingsNavLink", () => {
  it("keeps the active link accessible and activates navigation by keyboard", async () => {
    // Arrange
    const user = userEvent.setup();
    const navigate = vi.fn();
    const onClick = vi.fn();
    render(
      <NavigationProvider
        value={{
          currentPath: "/settings",
          conversationId: null,
          isNavigating: false,
          navigate,
        }}
      >
        <SettingsNavLink
          item={{
            to: "/settings",
            text: "SETTINGS$NAV_APPLICATION",
            subtitle: "",
            icon: <svg aria-hidden />,
          }}
          onClick={onClick}
        />
      </NavigationProvider>,
    );
    const link = screen.getByRole("link", { name: "Application settings" });

    // Act
    await user.tab();
    await user.keyboard("{Enter}");

    // Assert
    expect(link).toHaveFocus();
    expect(link).toHaveAttribute("aria-current", "page");
    expect(onClick).toHaveBeenCalledOnce();
    expect(navigate).toHaveBeenCalledWith("/settings", { replace: false });
  });
});
