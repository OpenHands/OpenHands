import { describe, it, expect, beforeEach, afterEach } from "vitest";
import {
  getEditorToken,
  transformVSCodeUrl,
  withEditorToken,
} from "#/utils/vscode-url-helper";

describe("transformVSCodeUrl", () => {
  const originalWindowLocation = window.location;

  beforeEach(() => {
    // Mock window.location
    Object.defineProperty(window, "location", {
      value: {
        hostname: "example.com",
      },
      writable: true,
    });
  });

  afterEach(() => {
    // Restore window.location
    Object.defineProperty(window, "location", {
      value: originalWindowLocation,
      writable: true,
    });
  });

  it("should return null if input is null", () => {
    expect(transformVSCodeUrl(null)).toBeNull();
  });

  it("should replace localhost with current hostname when they differ", () => {
    const input = "http://localhost:8080/?tkn=abc123&folder=/workspace";
    const expected = "http://example.com:8080/?tkn=abc123&folder=/workspace";

    expect(transformVSCodeUrl(input)).toBe(expected);
  });

  it("should not modify URL if hostname is not localhost", () => {
    const input = "http://otherhost:8080/?tkn=abc123&folder=/workspace";

    expect(transformVSCodeUrl(input)).toBe(input);
  });

  it("should not modify URL if current hostname is also localhost", () => {
    // Change the mocked hostname to localhost
    Object.defineProperty(window, "location", {
      value: {
        hostname: "localhost",
      },
      writable: true,
    });

    const input = "http://localhost:8080/?tkn=abc123&folder=/workspace";

    expect(transformVSCodeUrl(input)).toBe(input);
  });

  it.each([
    "not-a-valid-url",
    "javascript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd",
  ])("should reject %s", (input) => {
    expect(transformVSCodeUrl(input)).toBeNull();
  });
});

describe("getEditorToken", () => {
  it("reads the tkn the agent-server advertises", () => {
    expect(
      getEditorToken("http://localhost:8001/?tkn=editor-token&folder=/ws"),
    ).toBe("editor-token");
  });

  it.each([null, "http://localhost:8001/?folder=/ws"])(
    "returns null when there is no token in %s",
    (input) => {
      expect(getEditorToken(input)).toBeNull();
    },
  );
});

describe("withEditorToken", () => {
  it("swaps the token and keeps the rest of the exposed URL", () => {
    const exposed =
      "https://vscode-abc.runtime.dev/prefix/?tkn=session-key&folder=%2Fworkspace%2Fproject";

    expect(withEditorToken(exposed, "editor-token")).toBe(
      "https://vscode-abc.runtime.dev/prefix/?tkn=editor-token&folder=%2Fworkspace%2Fproject",
    );
  });

  it("adds the token when the exposed URL has none", () => {
    expect(withEditorToken("https://vscode.runtime.dev/", "editor-token")).toBe(
      "https://vscode.runtime.dev/?tkn=editor-token",
    );
  });

  it("returns null without a token", () => {
    expect(
      withEditorToken("https://vscode.runtime.dev/?tkn=x", null),
    ).toBeNull();
  });
});
