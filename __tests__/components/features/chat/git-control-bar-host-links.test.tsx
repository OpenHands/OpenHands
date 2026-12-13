import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { GitControlBarBranchButton } from "#/components/features/chat/git-control-bar-branch-button";
import { GitControlBarRepoButton } from "#/components/features/chat/git-control-bar-repo-button";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

const settings = vi.hoisted(() => ({
  provider_tokens_set: {} as Record<string, string | null>,
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => ({ data: settings }),
}));

describe("git control bar chip links on a self-hosted host", () => {
  it("builds repo and branch links on the host the bar resolved", () => {
    render(
      <>
        <GitControlBarRepoButton
          selectedRepository="acme/widgets"
          gitProvider="gitlab"
          providerHost="gitlab.example.test"
        />
        <GitControlBarBranchButton
          selectedRepository="acme/widgets"
          selectedBranch="main"
          gitProvider="gitlab"
          providerHost="gitlab.example.test"
        />
      </>,
    );

    const [repoLink, branchLink] = screen.getAllByRole("link");
    expect(repoLink).toHaveAttribute(
      "href",
      "https://gitlab.example.test/acme/widgets",
    );
    expect(branchLink).toHaveAttribute(
      "href",
      "https://gitlab.example.test/acme/widgets/-/tree/main",
    );
  });

  it("falls back to the provider connection's host without a resolved host", () => {
    settings.provider_tokens_set = { gitlab: "gitlab.corp.test" };
    render(
      <GitControlBarRepoButton
        selectedRepository="acme/widgets"
        gitProvider="gitlab"
      />,
    );

    expect(screen.getByRole("link")).toHaveAttribute(
      "href",
      "https://gitlab.corp.test/acme/widgets",
    );
    settings.provider_tokens_set = {};
  });

  it("uses the public host when the bar resolved none", () => {
    render(
      <GitControlBarRepoButton
        selectedRepository="acme/widgets"
        gitProvider="gitlab"
        providerHost={null}
      />,
    );

    expect(screen.getByRole("link")).toHaveAttribute(
      "href",
      "https://gitlab.com/acme/widgets",
    );
  });
});
