import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithProviders } from "test-utils";
import { I18nKey } from "#/i18n/declaration";
import { SettingsDropdownInput } from "./settings-dropdown-input";

const clearSelectionName = I18nKey.COMMON$CLEAR_SELECTION;

describe("SettingsDropdownInput", () => {
  it("renders a Clear selection button when the caller allows clearing", () => {
    renderWithProviders(
      <SettingsDropdownInput
        testId="title-llm-profile-input"
        name="title-llm-profile-input"
        items={[{ key: "automatic", label: "Automatic (recommended)" }]}
        selectedKey="automatic"
        onSelectionChange={() => {}}
      />,
    );

    expect(
      screen.getByRole("button", { name: clearSelectionName }),
    ).toBeInTheDocument();
  });

  it("renders no Clear selection button when the caller opts out", () => {
    renderWithProviders(
      <SettingsDropdownInput
        testId="agent-settings-router-select"
        name="agent-router"
        items={[{ key: "off", label: "Off" }]}
        selectedKey="off"
        isClearable={false}
        onSelectionChange={() => {}}
      />,
    );

    expect(
      screen.queryByRole("button", { name: clearSelectionName }),
    ).not.toBeInTheDocument();
  });

  it("uses an explicit accessible name without rendering an extra label", () => {
    renderWithProviders(
      <SettingsDropdownInput
        testId="agent-settings-router-select"
        name="agent-router"
        label=""
        ariaLabel="Model Router"
        selectedKey="off"
        items={[{ key: "off", label: "Off" }]}
      />,
    );

    expect(screen.getByRole("combobox", { name: "Model Router" })).toHaveValue(
      "Off",
    );
    expect(screen.queryByText("Model Router")).not.toBeInTheDocument();
  });
});
