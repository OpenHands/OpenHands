import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { GitControlBarRepoButton } from "#/components/features/chat/git-control-bar-repo-button";

// Mock react-i18next
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string) => key,
  }),
}));

// Mock GitProviderIcon
vi.mock("#/components/shared/git-provider-icon", () => ({
  GitProviderIcon: ({ gitProvider }: { gitProvider: string }) => (
    <span data-testid="git-provider-icon">{gitProvider}</span>
  ),
}));

// Mock GitExternalLinkIcon
vi.mock("#/components/features/chat/git-external-link-icon", () => ({
  GitExternalLinkIcon: () => (
    <span data-testid="git-external-link-icon">external</span>
  ),
}));

// Mock RepoForkedIcon
vi.mock("#/icons/repo-forked.svg?react", () => ({
  default: (props: Record<string, unknown>) => (
    <span data-testid={props["data-testid"] ?? "repo-forked-icon"}>forked</span>
  ),
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => ({ data: { provider_tokens_set: {} } }),
}));

// Mock constructRepositoryUrl
vi.mock("#/utils/utils", async (importOriginal) => {
  const actual = await importOriginal<typeof import("#/utils/utils")>();
  return {
    ...actual,
    constructRepositoryUrl: (provider: string, repo: string) =>
      `https://${provider}.com/${repo}`,
  };
});

describe("GitControlBarRepoButton", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  describe("when repository is connected", () => {
    it("should render as a link with repository name", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository="owner/repo"
          gitProvider="github"
        />,
      );

      const link = screen.getByRole("link");
      expect(link).toHaveAttribute("href", "https://github.com/owner/repo");
      expect(link).toHaveAttribute("target", "_blank");
      expect(screen.getByText("owner/repo")).toBeInTheDocument();
    });

    it("should show git provider icon and external link icon", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository="owner/repo"
          gitProvider="github"
        />,
      );

      expect(screen.getByTestId("git-provider-icon")).toBeInTheDocument();
      expect(screen.getByTestId("git-external-link-icon")).toBeInTheDocument();
    });

    it("should mark the repository as locked for the conversation", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository="owner/repo"
          gitProvider="github"
        />,
      );

      expect(screen.getByTestId("git-chip-lock-icon")).toBeInTheDocument();
    });

    it("should not show repo forked icon", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository="owner/repo"
          gitProvider="github"
        />,
      );

      expect(screen.queryByTestId("repo-forked-icon")).not.toBeInTheDocument();
    });
  });

  describe("when only a workspace name is provided", () => {
    it("should display the workspace name as the button text", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          workspaceName="test"
        />,
      );

      expect(screen.getByText("test")).toBeInTheDocument();
    });
  });

  describe("when an inert workspace name is provided", () => {
    it("should mark the workspace as locked for the conversation", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          workspaceName="my-project"
          disabled
        />,
      );

      expect(screen.getByTestId("git-chip-lock-icon")).toBeInTheDocument();
    });
  });

  describe("when no repository is connected", () => {
    it("should render as a button with 'Connect Repo' i18n key", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
        />,
      );

      const button = screen.getByRole("button");
      expect(button).toBeInTheDocument();
      expect(screen.getByText("COMMON$CONNECT_REPO")).toBeInTheDocument();
    });

    it("should show repo-forked icon for connect-repo CTA", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
        />,
      );

      expect(
        screen.getByTestId("git-control-bar-connect-repo-icon"),
      ).toBeInTheDocument();
    });

    it("should keep the connect-repo CTA unlocked", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          disabled
        />,
      );

      expect(
        screen.queryByTestId("git-chip-lock-icon"),
      ).not.toBeInTheDocument();
    });

    it("should not show external link icon", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
        />,
      );

      expect(
        screen.queryByTestId("git-external-link-icon"),
      ).not.toBeInTheDocument();
    });

    it("should call onClick when clicked", async () => {
      const handleClick = vi.fn();
      const user = userEvent.setup();

      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          onClick={handleClick}
        />,
      );

      await user.click(screen.getByRole("button"));
      expect(handleClick).toHaveBeenCalledTimes(1);
    });

    it("should be disabled when disabled prop is true", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          disabled={true}
        />,
      );

      const button = screen.getByRole("button");
      expect(button).toBeDisabled();
    });

    it("should be clickable when disabled prop is false", () => {
      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          disabled={false}
        />,
      );

      const button = screen.getByRole("button");
      expect(button).not.toBeDisabled();
    });

    it("should not call onClick when disabled", async () => {
      const handleClick = vi.fn();
      const user = userEvent.setup();

      render(
        <GitControlBarRepoButton
          selectedRepository={null}
          gitProvider={null}
          onClick={handleClick}
          disabled={true}
        />,
      );

      await user.click(screen.getByRole("button"));
      expect(handleClick).not.toHaveBeenCalled();
    });
  });
});
