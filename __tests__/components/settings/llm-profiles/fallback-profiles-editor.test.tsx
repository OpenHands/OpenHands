import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { FallbackProfilesEditor } from "#/components/features/settings/llm-profiles/fallback-profiles-editor";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { FallbackProfileMode } from "#/utils/llm-profile-fallback";

const PROFILES: ProfileInfo[] = [
  {
    name: "primary",
    model: "openai/gpt-4o",
    base_url: null,
    api_key_set: true,
  },
  {
    name: "backup-a",
    model: "deepseek/deepseek-v4.1-flash",
    base_url: null,
    api_key_set: true,
  },
  {
    name: "backup-b",
    model: "fireworks/deepseek-v4p1-flash",
    base_url: null,
    api_key_set: true,
  },
];

function renderEditor(
  value: string[],
  onChange = vi.fn(),
  excludedNames: string[] = ["primary"],
  mode: FallbackProfileMode = "retry_primary",
  onModeChange = vi.fn(),
) {
  return {
    onChange,
    onModeChange,
    ...renderWithProviders(
      <FallbackProfilesEditor
        value={value}
        profiles={PROFILES}
        excludedNames={excludedNames}
        onChange={onChange}
        mode={mode}
        onModeChange={onModeChange}
      />,
    ),
  };
}

describe("FallbackProfilesEditor", () => {
  it("shows an empty state and adds available profiles in order", async () => {
    const user = userEvent.setup();
    const { onChange } = renderEditor([]);

    expect(screen.getByTestId("fallback-profiles-empty")).toBeInTheDocument();

    await user.click(screen.getByTestId("fallback-profile-add"));
    await user.click(await screen.findByRole("option", { name: /backup-a/ }));

    expect(onChange).toHaveBeenCalledWith(["backup-a"]);
    expect(screen.queryByRole("option", { name: /primary/ })).toBeNull();
  });

  it("lets the user choose session-sticky fallback", async () => {
    const user = userEvent.setup();
    const onModeChange = vi.fn();
    renderEditor(
      ["backup-a"],
      vi.fn(),
      ["primary"],
      "retry_primary",
      onModeChange,
    );

    const select = screen.getByTestId("fallback-mode-select");
    expect(select).toHaveValue("retry_primary");
    await user.selectOptions(select, "sticky_session");
    expect(onModeChange).toHaveBeenCalledWith("sticky_session");
  });

  it("reorders and removes fallback profiles", async () => {
    const user = userEvent.setup();
    const { onChange, rerender } = renderEditor(["backup-a", "backup-b"]);

    expect(screen.getByTestId("fallback-profile-up-backup-a")).toBeDisabled();
    expect(screen.getByTestId("fallback-profile-down-backup-b")).toBeDisabled();

    await user.click(screen.getByTestId("fallback-profile-up-backup-b"));
    expect(onChange).toHaveBeenLastCalledWith(["backup-b", "backup-a"]);

    rerender(
      <FallbackProfilesEditor
        value={["backup-b", "backup-a"]}
        profiles={PROFILES}
        excludedNames={["primary"]}
        onChange={onChange}
      />,
    );

    await user.click(screen.getByTestId("fallback-profile-remove-backup-b"));
    expect(onChange).toHaveBeenLastCalledWith(["backup-a"]);
  });

  it("keeps a missing profile visible so it can be removed explicitly", async () => {
    const user = userEvent.setup();
    const { onChange } = renderEditor(["deleted-profile"]);

    expect(
      screen.getByTestId("fallback-profile-missing-deleted-profile"),
    ).toBeInTheDocument();

    await user.click(
      screen.getByTestId("fallback-profile-remove-deleted-profile"),
    );
    expect(onChange).toHaveBeenCalledWith([]);
  });
});
