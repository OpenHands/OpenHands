import { describe, expect, it } from "vitest";
import { parseGitTreeUrl } from "#/utils/parse-git-tree-url";
import { parseGitRemoteUrl } from "#/utils/parse-git-remote-url";
import { constructBranchUrl } from "#/utils/utils";

describe("parse-git-tree-url", () => {
  describe("parseGitTreeUrl", () => {
    it.each([
      [
        "https://github.com/OpenHands/canvas-apps/tree/main/conversation-search-sidecar",
        "https://github.com/OpenHands/canvas-apps",
        "main",
        "conversation-search-sidecar",
      ],
      [
        "https://github.example.com/o/r.git/tree/v1.2/apps/demo/",
        "https://github.example.com/o/r",
        "v1.2",
        "apps/demo",
      ],
      [
        "https://gitlab.com/group/subgroup/repo/-/tree/main/apps/demo",
        "https://gitlab.com/group/subgroup/repo",
        "main",
        "apps/demo",
      ],
      [
        "https://git.example.com/o/r/-/tree/dev",
        "https://git.example.com/o/r",
        "dev",
        null,
      ],
      [
        "https://oauth2:tok@gitlab.example.com:8443/g/r/-/tree/main/x",
        "https://oauth2:tok@gitlab.example.com:8443/g/r",
        "main",
        "x",
      ],
      [
        "https://bitbucket.org/ws/repo/src/main/apps/demo/",
        "https://bitbucket.org/ws/repo",
        "main",
        "apps/demo",
      ],
      [
        "https://codeberg.org/o/r/src/branch/main/apps/demo",
        "https://codeberg.org/o/r",
        "main",
        "apps/demo",
      ],
    ])("splits %s", (url, source, ref, repoPath) => {
      expect(parseGitTreeUrl(url)).toEqual({ source, ref, repoPath });
    });

    it.each([
      "https://github.com/o/r",
      "https://gitlab.com/o/r.git",
      "git@gitlab.com:o/r.git",
      "github:o/r",
      "/local/path",
      "https://github.com/o/r/blob/main/README.md",
    ])("returns null for %s", (source) => {
      expect(parseGitTreeUrl(source)).toBeNull();
    });
  });
});

describe("parse-git-remote-url", () => {
  describe("parseGitRemoteUrl", () => {
    it("returns null for empty/whitespace input", () => {
      expect(parseGitRemoteUrl(undefined)).toBeNull();
      expect(parseGitRemoteUrl(null)).toBeNull();
      expect(parseGitRemoteUrl("")).toBeNull();
      expect(parseGitRemoteUrl("   ")).toBeNull();
    });

    it("parses HTTPS GitHub URLs and strips the .git suffix", () => {
      const result = parseGitRemoteUrl("https://github.com/owner/repo.git");
      expect(result).toEqual({
        url: "https://github.com/owner/repo.git",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
    });

    it("strips the .git suffix when an HTTPS URL has a trailing slash", () => {
      const result = parseGitRemoteUrl(
        "https://github.com/OpenHands/OpenHands.git/",
      );
      expect(result?.repository).toBe("OpenHands/OpenHands");
    });

    it("parses HTTPS GitHub URLs without a .git suffix", () => {
      const result = parseGitRemoteUrl("https://github.com/owner/repo");
      expect(result?.repository).toBe("owner/repo");
      expect(result?.provider).toBe("github");
    });

    it("parses SSH-style git@host:owner/repo URLs", () => {
      const result = parseGitRemoteUrl("git@github.com:owner/repo.git");
      expect(result).toEqual({
        url: "git@github.com:owner/repo.git",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
    });

    it("parses user-less scp-like remotes for known hosts", () => {
      expect(parseGitRemoteUrl("github.com:owner/repo.git")).toEqual({
        url: "github.com:owner/repo.git",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
      expect(parseGitRemoteUrl("github.com:owner/repo")).toEqual({
        url: "github.com:owner/repo",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
      expect(parseGitRemoteUrl("github.com:/owner/repo.git")).toEqual({
        url: "github.com:/owner/repo.git",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
    });

    it("parses user-less scp-like SSH config aliases with unknown hosts", () => {
      expect(parseGitRemoteUrl("gh-work:owner/repo.git")).toEqual({
        url: "gh-work:owner/repo.git",
        host: "gh-work",
        repository: "owner/repo",
        provider: null,
      });
      expect(parseGitRemoteUrl("gh_work:owner/repo")).toEqual({
        url: "gh_work:owner/repo",
        host: "gh_work",
        repository: "owner/repo",
        provider: null,
      });
    });

    it("maps user-less Azure DevOps SSH hosts to their web host", () => {
      expect(
        parseGitRemoteUrl("ssh.dev.azure.com:v3/org/project/repo"),
      ).toEqual({
        url: "ssh.dev.azure.com:v3/org/project/repo",
        host: "dev.azure.com",
        repository: "org/project/repo",
        provider: "azure_devops",
      });
    });

    it("parses ssh:// URLs", () => {
      const result = parseGitRemoteUrl("ssh://git@gitlab.com/owner/repo.git");
      expect(result?.host).toBe("gitlab.com");
      expect(result?.repository).toBe("owner/repo");
      expect(result?.provider).toBe("gitlab");
    });

    it("parses ssh:// URLs that carry an explicit port", () => {
      const result = parseGitRemoteUrl(
        "ssh://git@git.example.com:2222/owner/repo.git",
      );
      expect(result?.host).toBe("git.example.com");
      expect(result?.repository).toBe("owner/repo");
    });

    // The shorthand match would read `github.com:owner` as host and port; only
    // a colon segment that is a port belongs to the host.
    it("parses ssh:// URLs whose colon segment is a path, not a port", () => {
      const result = parseGitRemoteUrl("ssh://git@github.com:owner/repo.git");
      expect(result).toEqual({
        url: "ssh://git@github.com:owner/repo.git",
        host: "github.com",
        repository: "owner/repo",
        provider: "github",
      });
    });

    it("parses http URLs that carry credentials and a port", () => {
      const result = parseGitRemoteUrl(
        "http://user@git.example.com:8080/owner/repo.git",
      );
      expect(result).toEqual({
        url: "http://user@git.example.com:8080/owner/repo.git",
        host: "git.example.com",
        repository: "owner/repo",
        provider: null,
      });
    });

    it("parses https URLs that carry a user:password pair and a port", () => {
      const result = parseGitRemoteUrl(
        "https://user:tok@git.example.com:8443/owner/repo.git",
      );
      expect(result).toEqual({
        url: "https://user:tok@git.example.com:8443/owner/repo.git",
        host: "git.example.com",
        repository: "owner/repo",
        provider: null,
      });
    });

    it("parses Bitbucket Cloud URLs", () => {
      const result = parseGitRemoteUrl("https://bitbucket.org/owner/repo.git");
      expect(result?.provider).toBe("bitbucket");
      expect(result?.repository).toBe("owner/repo");
    });

    it("normalizes Azure DevOps paths by removing the _git segment", () => {
      const result = parseGitRemoteUrl(
        "https://dev.azure.com/org/project/_git/repo",
      );
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("org/project/repo");
    });

    it("parses Azure DevOps SSH URLs, dropping the v3 prefix", () => {
      const result = parseGitRemoteUrl(
        "git@ssh.dev.azure.com:v3/org/project/repo",
      );
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("org/project/repo");
    });

    it("parses Azure DevOps ssh:// URLs", () => {
      const result = parseGitRemoteUrl(
        "ssh://git@ssh.dev.azure.com/v3/org/project/repo",
      );
      expect(result?.host).toBe("dev.azure.com");
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("org/project/repo");
    });

    it("parses Azure DevOps ssh:// URLs that carry an explicit port", () => {
      const result = parseGitRemoteUrl(
        "ssh://git@ssh.dev.azure.com:22/v3/org/project/repo",
      );
      expect(result?.host).toBe("dev.azure.com");
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("org/project/repo");
    });

    it("parses legacy visualstudio.com SSH URLs", () => {
      const result = parseGitRemoteUrl(
        "git@vs-ssh.visualstudio.com:v3/org/project/repo",
      );
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("org/project/repo");
    });

    it("keeps an Azure DevOps organization actually named v3", () => {
      const result = parseGitRemoteUrl(
        "https://dev.azure.com/v3/project/_git/repo",
      );
      expect(result?.repository).toBe("v3/project/repo");
    });

    it("preserves nested paths for unknown self-hosted hosts", () => {
      const result = parseGitRemoteUrl(
        "https://git.example.com/group/subgroup/repo.git",
      );
      expect(result?.host).toBe("git.example.com");
      expect(result?.repository).toBe("group/subgroup/repo");
      expect(result?.provider).toBeNull();
    });

    it("handles SSH-style URLs against unknown hosts", () => {
      const result = parseGitRemoteUrl("git@git.example.com:team/repo.git");
      expect(result?.host).toBe("git.example.com");
      expect(result?.repository).toBe("team/repo");
      expect(result?.provider).toBeNull();
    });

    it("decodes percent-encoded Azure DevOps project names", () => {
      const result = parseGitRemoteUrl(
        "https://dev.azure.com/qa-org/Web%20Apps/_git/qa-azure-repo",
      );
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("qa-org/Web Apps/qa-azure-repo");
    });

    it("decodes percent-encoded Azure DevOps SSH remotes", () => {
      const result = parseGitRemoteUrl(
        "git@ssh.dev.azure.com:v3/qa-org/Web%20Apps/qa-azure-repo",
      );
      expect(result?.provider).toBe("azure_devops");
      expect(result?.repository).toBe("qa-org/Web Apps/qa-azure-repo");
    });

    it("decodes percent-encoded GitHub and GitLab segments", () => {
      const github = parseGitRemoteUrl(
        "https://github.com/qa-example/qa%2Df07%20repo.git",
      );
      expect(github?.repository).toBe("qa-example/qa-f07 repo");

      const gitlab = parseGitRemoteUrl(
        "https://gitlab.com/qa-group/Web%20Apps/qa-f07-repo.git",
      );
      expect(gitlab?.repository).toBe("qa-group/Web Apps/qa-f07-repo");
    });

    it("keeps an encoded slash encoded, so segment structure survives", () => {
      // A decoded %2F would split the project into two segments and the
      // Azure link would lose its _git layout (review of #18817).
      const result = parseGitRemoteUrl(
        "https://dev.azure.com/org/a%2Fb/_git/repo",
      );
      expect(result?.repository).toBe("org/a%2Fb/repo");
    });

    it("falls back to the raw segment when an escape is malformed", () => {
      const result = parseGitRemoteUrl(
        "https://github.com/qa-example/%E0%A4%A",
      );
      expect(result?.repository).toBe("qa-example/%E0%A4%A");
    });

    it("returns null for unparseable strings", () => {
      expect(parseGitRemoteUrl("not a url")).toBeNull();
    });

    it.each([
      "C:/src/repo",
      "C:\\src\\repo",
      "c:src/repo",
      "./local:dir/repo",
      "../x:y",
      "/abs/path:foo",
      "dir/sub:repo",
      "file:///path/to/repo",
      "github.com:",
    ])(
      "returns null for local paths, drive letters, and empty scp paths (%s)",
      (remote) => {
        expect(parseGitRemoteUrl(remote)).toBeNull();
      },
    );

    it("treats a host named after an Object.prototype member as a plain host", () => {
      const result = parseGitRemoteUrl("http://constructor/owner/repo.git");
      expect(result?.host).toBe("constructor");
      expect(result?.repository).toBe("owner/repo");
    });
  });
});

describe("azure-devops-remote-links", () => {
  // Spans both modules on purpose: a remote is only useful once the parsed
  // fields reach a link builder, and an Azure DevOps SSH remote used to parse
  // into values `constructBranchUrl` could not build from.
  function branchLinkFor(remoteUrl: string, branch: string): string {
    const parsed = parseGitRemoteUrl(remoteUrl);
    if (!parsed?.provider) return "";
    return constructBranchUrl(
      parsed.provider,
      parsed.repository ?? "",
      branch,
      parsed.host,
    );
  }

  describe("Azure DevOps remotes resolve a browsable branch link", () => {
    const expected =
      "https://dev.azure.com/myorg/myproject/_git/myrepo?version=GBmain";

    it("builds a branch link from an HTTPS remote", () => {
      expect(
        branchLinkFor(
          "https://dev.azure.com/myorg/myproject/_git/myrepo",
          "main",
        ),
      ).toBe(expected);
    });

    it("builds the same branch link from the SSH remote", () => {
      expect(
        branchLinkFor(
          "git@ssh.dev.azure.com:v3/myorg/myproject/myrepo",
          "main",
        ),
      ).toBe(expected);
    });

    it("builds the same branch link from a legacy visualstudio.com SSH remote", () => {
      expect(
        branchLinkFor(
          "git@vs-ssh.visualstudio.com:v3/myorg/myproject/myrepo",
          "main",
        ),
      ).toBe(expected);
    });
  });
});
