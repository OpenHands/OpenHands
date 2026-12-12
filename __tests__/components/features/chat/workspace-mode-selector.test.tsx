import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { WorkspaceModeSelector } from "#/components/features/chat/workspace-mode-selector";
import { getWorkspaceModeChoices } from "#/utils/workspace-mode";

describe("WorkspaceModeSelector", () => {
  it("opens the menu and calls onChange when an option is selected", () => {
    const onChange = vi.fn();
    render(
      <WorkspaceModeSelector
        value="local_repo"
        options={["local_repo", "new_worktree"]}
        backendKind="local"
        onChange={onChange}
      />,
    );

    fireEvent.click(screen.getByTestId("workspace-mode-selector"));
    fireEvent.click(
      screen.getByTestId("workspace-mode-selector-option-new_worktree"),
    );

    expect(onChange).toHaveBeenCalledWith("new_worktree");
  });

  it("shows all environment choices with disabled helper text when unavailable", () => {
    const onChange = vi.fn();
    const choices = getWorkspaceModeChoices({
      dockerSelectable: false,
      hasWorkspace: false,
    });

    render(
      <WorkspaceModeSelector
        value="local_repo"
        options={["local_repo"]}
        choices={choices}
        backendKind="local"
        onChange={onChange}
      />,
    );

    fireEvent.click(screen.getByTestId("workspace-mode-selector"));

    const worktreeOption = screen.getByTestId(
      "workspace-mode-selector-option-new_worktree",
    );
    const dockerOption = screen.getByTestId(
      "workspace-mode-selector-option-docker_container",
    );

    expect(worktreeOption).toBeDisabled();
    expect(worktreeOption).toHaveTextContent(
      "CHAT$ENVIRONMENT_WORKTREE_REQUIRES_WORKSPACE",
    );
    expect(dockerOption).toBeDisabled();
    expect(dockerOption).toHaveTextContent(
      "CHAT$ENVIRONMENT_DOCKER_UNAVAILABLE",
    );

    fireEvent.click(worktreeOption);
    fireEvent.click(dockerOption);
    expect(onChange).not.toHaveBeenCalled();
  });

  it("supports chip default and icon-only display mode with menu toggle", () => {
    const onDisplayModeChange = vi.fn();
    const { rerender } = render(
      <WorkspaceModeSelector
        value="local_repo"
        options={["local_repo", "new_worktree"]}
        backendKind="local"
        onChange={vi.fn()}
        displayMode="chip"
        onDisplayModeChange={onDisplayModeChange}
      />,
    );

    const trigger = screen.getByTestId("workspace-mode-selector");
    expect(trigger).toHaveAttribute("data-display-mode", "chip");

    fireEvent.click(trigger);
    fireEvent.click(
      screen.getByTestId("workspace-mode-selector-icon-only-toggle"),
    );
    expect(onDisplayModeChange).toHaveBeenCalledWith("icon-only");

    rerender(
      <WorkspaceModeSelector
        value="local_repo"
        options={["local_repo", "new_worktree"]}
        backendKind="local"
        onChange={vi.fn()}
        displayMode="icon-only"
        onDisplayModeChange={onDisplayModeChange}
      />,
    );
    expect(screen.getByTestId("workspace-mode-selector")).toHaveAttribute(
      "data-display-mode",
      "icon-only",
    );
  });
});
