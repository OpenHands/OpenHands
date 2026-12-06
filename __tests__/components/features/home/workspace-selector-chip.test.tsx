import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { WorkspaceSelectorChip } from "#/components/features/home/workspace-selector-chip";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

describe("WorkspaceSelectorChip", () => {
  it("renders No Workspace as an active selected chip with chevron and 3-group menu", () => {
    const onSelectWorkspace = vi.fn();
    const onBrowseModal = vi.fn();
    const recentWorkspaces = [
      { id: "w1", name: "OpenHands", path: "/dev/OpenHands" },
    ];

    render(
      <WorkspaceSelectorChip
        kind="local"
        selectedWorkspace={null}
        recentWorkspaces={recentWorkspaces}
        onSelectWorkspace={onSelectWorkspace}
        onBrowseModal={onBrowseModal}
      />,
    );

    const trigger = screen.getByTestId("open-workspace-button");
    expect(trigger).toHaveTextContent("HOME$NO_WORKSPACE_OPTION");
    expect(trigger).toHaveClass("bg-interactive-selected");

    fireEvent.click(trigger);

    expect(screen.getByTestId("workspace-option-none")).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(
      screen.getByTestId("workspace-option-new-folder"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("workspace-recent-option-OpenHands"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("workspace-option-browse")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("workspace-recent-option-OpenHands"));
    expect(onSelectWorkspace).toHaveBeenCalledWith(recentWorkspaces[0]);

    fireEvent.click(trigger);
    fireEvent.click(screen.getByTestId("workspace-option-browse"));
    expect(onBrowseModal).toHaveBeenCalledOnce();
  });

  it("renders No Repository as an active selected chip with recent repos and search modal trigger", () => {
    const onSelectRepository = vi.fn();
    const onBrowseModal = vi.fn();
    const recentRepositories = [
      {
        id: "r1",
        full_name: "OpenHands/OpenHands",
        git_provider: "github" as const,
        is_public: true,
        main_branch: "main",
      },
    ];

    render(
      <WorkspaceSelectorChip
        kind="cloud"
        selectedRepository={null}
        recentRepositories={recentRepositories}
        onSelectRepository={onSelectRepository}
        onBrowseModal={onBrowseModal}
      />,
    );

    const trigger = screen.getByTestId("open-repository-button");
    expect(trigger).toHaveTextContent("COMMON$NO_REPOSITORY");
    expect(trigger).toHaveClass("bg-interactive-selected");

    fireEvent.click(trigger);
    expect(screen.getByTestId("repository-option-none")).toHaveAttribute(
      "aria-checked",
      "true",
    );
    fireEvent.click(
      screen.getByTestId("repository-recent-option-OpenHands/OpenHands"),
    );
    expect(onSelectRepository).toHaveBeenCalledWith(recentRepositories[0]);

    fireEvent.click(trigger);
    fireEvent.click(screen.getByTestId("repository-option-search"));
    expect(onBrowseModal).toHaveBeenCalledOnce();
  });
});
