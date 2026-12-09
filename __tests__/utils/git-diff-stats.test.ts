import { describe, expect, it } from "vitest";
import {
  countGitChangeDiffStats,
  countUnifiedDiffStats,
} from "#/utils/git-diff-stats";

describe("git-diff-stats", () => {
  it("counts hunk lines whose content starts with -- or ++", () => {
    const diff = [
      "--- a/file.txt",
      "+++ b/file.txt",
      "@@ -1,3 +1,3 @@",
      " keep this line",
      "-normal deleted line",
      "--- a deleted line that starts with two dashes",
      "+normal added line",
      "+++ an added line that starts with two pluses",
    ].join("\n");

    expect(countUnifiedDiffStats(diff)).toEqual({
      additions: 2,
      deletions: 2,
    });
  });

  it("handles multi-file diffs without counting subsequent file headers", () => {
    const multiDiff = [
      "diff --git a/file1.txt b/file1.txt",
      "--- a/file1.txt",
      "+++ b/file1.txt",
      "@@ -1,1 +1,1 @@",
      "-old1",
      "+new1",
      "diff --git a/file2.txt b/file2.txt",
      "--- a/file2.txt",
      "+++ b/file2.txt",
      "@@ -1,1 +1,1 @@",
      "-old2",
      "+new2",
    ].join("\n");

    expect(countUnifiedDiffStats(multiDiff)).toEqual({
      additions: 2,
      deletions: 2,
    });
  });

  it("integrates with countGitChangeDiffStats", () => {
    const diff = [
      "@@ -1,3 +1,3 @@",
      " keep this line",
      "-normal deleted line",
      "--- a deleted line that starts with two dashes",
      "+normal added line",
      "+++ an added line that starts with two pluses",
    ].join("\n");

    expect(countGitChangeDiffStats({ diff } as never)).toEqual({
      additions: 2,
      deletions: 2,
    });
  });

  it("treats a deleted binary file as having no line stats", () => {
    // Arrange: the server decodes a binary blob into text with replacement,
    // which keeps its NUL bytes.
    const stats = countGitChangeDiffStats({
      original: "\uFFFDPNG\r\n\u001a\n\u0000\u0000\u0000\rIHDR",
      modified: "",
    });

    // Assert: git counts no lines for a binary file.
    expect(stats).toEqual({ additions: 0, deletions: 0 });
  });

  it("counts a deleted text file that is not valid UTF-8", () => {
    // Arrange: a two-line Latin-1 file containing "caf\u00E9" reaches us with the
    // \u00E9 byte decoded as U+FFFD.
    const stats = countGitChangeDiffStats({
      original: "caf\uFFFD\nau lait",
      modified: "",
    });

    // Assert: git counts both lines as deleted.
    expect(stats).toEqual({ additions: 0, deletions: 2 });
  });

  it("counts a literal U+FFFD in a valid UTF-8 text file", () => {
    const stats = countGitChangeDiffStats({
      original: "const marker = 'a';",
      modified: "const marker = '\uFFFD';",
    });

    expect(stats).toEqual({ additions: 1, deletions: 1 });
  });

  it("only looks for a NUL byte in the first 8000 characters, like git", () => {
    // Arrange: a long text file with a NUL byte after git's sniff window.
    const original = `${"x".repeat(8000)}\nend`;
    const modified = `${"x".repeat(8000)}\nend\u0000`;

    // Assert: git still diffs it as text.
    expect(countGitChangeDiffStats({ original, modified })).toEqual({
      additions: 1,
      deletions: 1,
    });
  });

  it("counts a key added to a JSON object as only the inserted lines", () => {
    // Arrange: every inserted line also occurs further down the file.
    const original = ["{", '  "a": {', '    "v": 1', "  },", "}"].join("\n");
    const modified = [
      "{",
      '  "n": {',
      '    "v": 1',
      "  },",
      '  "a": {',
      '    "v": 1',
      "  },",
      "}",
    ].join("\n");

    // Act
    const stats = countGitChangeDiffStats({ original, modified });

    // Assert
    expect(stats).toEqual({ additions: 3, deletions: 0 });
  });

  it("counts a moved line as one addition and one deletion", () => {
    expect(
      countGitChangeDiffStats({ original: "a\nb\nc", modified: "c\na\nb" }),
    ).toEqual({ additions: 1, deletions: 1 });
  });

  it("counts an entry added at the top of a large lockfile-like file", () => {
    // Arrange
    const entry = (i: number) => [`  "pkg-${i}": {`, '    "dev": true', "  },"];
    const entries = Array.from({ length: 5000 }, (_, i) => entry(i)).flat();
    const original = ["{", ...entries, "}"].join("\n");
    const modified = ["{", ...entry(-1), ...entries, "}"].join("\n");

    // Act
    const stats = countGitChangeDiffStats({ original, modified });

    // Assert
    expect(stats).toEqual({ additions: 3, deletions: 0 });
  });

  it("returns consistent counts when every shared line is reordered", () => {
    // Arrange: reversing the file is the costliest alignment to search.
    const lines = Array.from({ length: 5000 }, (_, i) => `line ${i}`);

    // Act
    const stats = countGitChangeDiffStats({
      original: lines.join("\n"),
      modified: [...lines].reverse().join("\n"),
    });

    // Assert: the smallest diff keeps one line, so 4999 lines changed each way.
    expect(stats.additions).toBe(stats.deletions);
    expect(stats.additions).toBeGreaterThanOrEqual(4999);
    expect(stats.additions).toBeLessThanOrEqual(5000);
  });

  it("counts a moved half of a large file as one move", () => {
    // Arrange: the second half moves above the first half.
    const lines = Array.from({ length: 15000 }, (_, i) => `line ${i}`);
    const original = `${lines.join("\n")}\n`;
    const modified = `${[...lines.slice(7500), ...lines.slice(0, 7500)].join("\n")}\n`;

    // Act
    const stats = countGitChangeDiffStats({ original, modified });

    // Assert: git diff --numstat --minimal reports 7500 7500 for these texts.
    expect(stats).toEqual({ additions: 7500, deletions: 7500 });
  });

  it("matches repeated lines around a moved block of lockfile entries", () => {
    // Arrange: only the package name lines are unique.
    const entry = (i: number) => [`  "pkg-${i}": {`, '    "dev": true', "  },"];
    const entries = Array.from({ length: 5000 }, (_, i) => entry(i)).flat();
    const original = ["{", ...entries, "}"].join("\n");
    const modified = [
      "{",
      ...entries.slice(7500),
      ...entries.slice(0, 7500),
      "}",
    ].join("\n");

    // Act
    const stats = countGitChangeDiffStats({ original, modified });

    // Assert: git diff --numstat --minimal reports 5000 5000.
    expect(stats).toEqual({ additions: 5000, deletions: 5000 });
  });
});
