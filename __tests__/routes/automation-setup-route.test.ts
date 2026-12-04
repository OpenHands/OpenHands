import { describe, expect, it } from "vitest";
import routes from "#/routes";
import { clientLoader } from "#/routes/automation-setup-route";

function loadTemplate(automationId: string, search = "") {
  return clientLoader({
    params: { automationId },
    request: new Request(
      `http://localhost/automations/new/${automationId}${search}`,
    ),
  } as Parameters<typeof clientLoader>[0]);
}

describe("automation setup route", () => {
  it("replaces the legacy custom template URL with the native editor, retaining draft links", () => {
    const result = loadTemplate("custom-automation", "?draftId=existing-draft");
    expect(result).toBeInstanceOf(Response);
    if (!(result instanceof Response)) return;
    expect(result.headers.get("Location")).toBe(
      "/automations/setup?draftId=existing-draft",
    );
    expect(result.headers.has("X-Remix-Replace")).toBe(true);
  });

  it("still opens other templates and rejects unknown IDs", () => {
    expect(loadTemplate("github-pr-reviewer")).toEqual({
      automationId: "github-pr-reviewer",
    });
    expect(() => loadTemplate("unknown-template")).toThrow(Response);
  });
  it("claims the path an automation card links to", () => {
    // Arrange — a card that ships a setup experience links to
    // `/automations/new/<id>`, so a route has to serve that shape.
    const rootLayout = routes.find(
      (route) => route.file === "routes/root-layout.tsx",
    );

    // Act
    const setupRoute = rootLayout?.children?.find(
      (route) => route.file === "routes/automation-setup-route.tsx",
    );

    // Assert
    expect(setupRoute?.path).toBe("automations/new/:automationId");
  });
});
