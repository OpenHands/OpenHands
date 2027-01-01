import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import { I18nKey } from "#/i18n/declaration";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import type { Backend } from "#/api/backend-registry/types";
import AutomationEvents, { clientLoader } from "#/routes/automation-events";
import translations from "#/i18n/translation.json";

const englishText = (key: string) =>
  (translations as Record<string, Record<string, string> | undefined>)[key]?.en;

// The pinned extensions release predates Events; exercise the real host admission
// against a candidate with the same four Events fields as the next release.
vi.mock("#/manifests/manifest-sources", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/manifests/manifest-sources")>();
  const { createInterfaceManifestWithSubPages } =
    await import("../manifests/manifest-test-data");
  const base = createInterfaceManifestWithSubPages();
  return {
    ...actual,
    AUTOMATION_INTERFACE_CANDIDATE: {
      ...base,
      routes: { ...base.routes, events: "/automations/events" },
      pages: {
        ...base.pages,
        events: {
          title: "Event sources",
          description: "Manage custom webhook event sources.",
        },
      },
      endpoints: { ...base.endpoints, webhooks: "/v1/webhooks" },
      navigation: {
        ...base.navigation,
        subPages: [
          ...(base.navigation.subPages ?? []),
          { page: "events", label: "Events", icon: "activity" },
        ],
      },
    },
  };
});

const localBackend: Backend = {
  id: "local-1",
  name: "Local",
  // Same origin as the jsdom page: under msw 3 a cross-origin request carrying
  // the session header first sends a CORS preflight (OPTIONS), which the
  // handlers below do not answer, so the page never receives its sources.
  host: window.location.origin,
  apiKey: "session-key",
  kind: "local",
};
const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "test-bearer-key",
  kind: "cloud",
};
const webhook = {
  id: "webhook-1",
  org_id: "org-1",
  name: "Issues",
  source: "issues",
  webhook_url: "https://example.com/v1/events/org-1/issues",
  event_key_expr: "type",
  signature_header: "X-Signature-256",
  signature_scheme: "hmac_sha256",
  enabled: true,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
};

function renderEvents() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <MemoryRouter initialEntries={["/automations/events"]}>
          <AutomationEvents />
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
});

afterEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("automation Events page", () => {
  it("admits the declared route, shows the reachability notice, and lists paginated sources", async () => {
    server.use(
      http.get("*/api/automation/v1/webhooks", ({ request }) => {
        const offset = Number(new URL(request.url).searchParams.get("offset"));
        return HttpResponse.json({
          webhooks:
            offset === 0
              ? [webhook]
              : [{ ...webhook, id: "webhook-2", name: "Comments" }],
          total: 2,
        });
      }),
    );
    expect(clientLoader()).toBeNull();
    renderEvents();
    expect(screen.getByRole("note")).toHaveTextContent(
      I18nKey.AUTOMATIONS$EVENTS$REACHABILITY_WARNING,
    );
    expect(await screen.findByText("Issues")).toBeInTheDocument();
    expect(screen.getByText(webhook.webhook_url)).toBeInTheDocument();
    const header = screen.getByTestId("automation-events-header");
    expect(
      within(header).getByRole("heading", { name: "Event sources" }),
    ).toBeInTheDocument();
    const createButton = within(header).getByRole("button", {
      name: I18nKey.AUTOMATIONS$EVENTS$ADD,
    });
    expect(createButton).toHaveClass("h-9", "bg-base-secondary");
    expect(createButton).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(createButton);
    expect(
      within(header).getByRole("button", { name: I18nKey.BUTTON$CANCEL }),
    ).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(
      within(header).getByRole("button", { name: I18nKey.BUTTON$CANCEL }),
    );
    await userEvent.click(
      screen.getByRole("button", {
        name: I18nKey.AUTOMATIONS$EVENTS$LOAD_MORE,
      }),
    );
    expect(await screen.findByText("Comments")).toBeInTheDocument();
  });

  it("retries a failed list request and displays the resulting sources", async () => {
    let requests = 0;
    server.use(
      http.get("*/api/automation/v1/webhooks", () => {
        requests += 1;
        return requests < 3
          ? HttpResponse.json(
              { detail: "Service unavailable" },
              { status: 503 },
            )
          : HttpResponse.json({ webhooks: [webhook], total: 1 });
      }),
    );
    renderEvents();
    expect(
      await screen.findByRole("alert", {}, { timeout: 3000 }),
    ).toHaveTextContent(I18nKey.AUTOMATIONS$EVENTS$FETCH_ERROR);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$ERROR_RETRY }),
    );
    expect(await screen.findByText("Issues")).toBeInTheDocument();
  });

  it("creates a source and shows a generated secret only until dismissed", async () => {
    const requests: unknown[] = [];
    let created = false;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({
          webhooks: created ? [webhook] : [],
          total: created ? 1 : 0,
        }),
      ),
      http.post("*/api/automation/v1/webhooks", async ({ request }) => {
        requests.push(await request.json());
        created = true;
        return HttpResponse.json(
          { ...webhook, webhook_secret: "generated-signing-secret" },
          { status: 201 },
        );
      }),
    );
    renderEvents();
    expect(
      await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY),
    ).toBeInTheDocument();
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Issues",
    );
    const sourceIdField = screen.getByRole("textbox", {
      name: I18nKey.AUTOMATIONS$EVENTS$SOURCE,
    });
    expect(sourceIdField).toHaveAccessibleDescription(
      I18nKey.AUTOMATIONS$EVENTS$SOURCE_HELP,
    );
    expect(sourceIdField).toHaveAttribute(
      "placeholder",
      I18nKey.AUTOMATIONS$EVENTS$SOURCE_PLACEHOLDER,
    );
    const sourcePattern = new RegExp(
      `^(?:${sourceIdField.getAttribute("pattern")})$`,
      "v",
    );
    for (const [source, valid] of [
      ["a", true],
      ["issues", true],
      ["my-source-1", true],
      ["a".repeat(50), true],
      ["QA_bad id", false],
      ["-issues", false],
      ["issues-", false],
      ["Issues", false],
      ["a".repeat(51), false],
    ] as const) {
      expect(sourcePattern.test(source), source).toBe(valid);
    }
    await userEvent.type(sourceIdField, "issues");
    await userEvent.click(
      screen.getByRole("button", {
        name: I18nKey.AUTOMATIONS$EVENTS$ADD,
      }),
    );
    expect(
      await screen.findByText("generated-signing-secret"),
    ).toBeInTheDocument();
    expect(requests).toEqual([
      {
        name: "Issues",
        source: "issues",
        event_key_expr: "type",
        signature_header: "X-Signature-256",
        signature_scheme: "hmac_sha256_hex",
      },
    ]);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$DONE }),
    );
    expect(
      screen.queryByText("generated-signing-secret"),
    ).not.toBeInTheDocument();
    expect(await screen.findByText("Issues")).toBeInTheDocument();
  });

  it("creates a Slack v0 source with the Slack header, event key and signing secret", async () => {
    let submitted: unknown;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
      http.post("*/api/automation/v1/webhooks", async ({ request }) => {
        submitted = await request.json();
        return HttpResponse.json(webhook, { status: 201 });
      }),
    );
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    const scheme = screen.getByRole("combobox", {
      name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
    });
    expect(scheme).toHaveValue("hmac_sha256_hex");
    expect(
      screen.getByLabelText(/AUTOMATION_SETUP\$CUSTOM_WEBHOOK_SECRET/),
    ).not.toBeRequired();
    expect(
      within(scheme)
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual([
      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_HMAC,
      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_STANDARD,
      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_SLACK,
    ]);
    await userEvent.selectOptions(scheme, "slack_v0");
    expect(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER,
      }),
    ).toHaveValue("X-Slack-Signature");
    expect(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
      }),
    ).toHaveValue("event.type");
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$EVENTS$SLACK_SIGNING_SECRET_HELP),
    ).toBeInTheDocument();
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Slack",
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: /AUTOMATIONS\$EVENTS\$SOURCE/ }),
      "slack",
    );
    const secretInput = screen.getByLabelText(
      /AUTOMATIONS\$EVENTS\$SLACK_SIGNING_SECRET/,
    );
    expect(secretInput).toBeRequired();
    await userEvent.type(secretInput, "slack-signing-secret");
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$CREATED_WITH_OWN_SECRET);
    expect(submitted).toEqual({
      name: "Slack",
      source: "slack",
      event_key_expr: "event.type",
      signature_header: "X-Slack-Signature",
      signature_scheme: "slack_v0",
      webhook_secret: "slack-signing-secret",
    });
    expect(screen.queryByText("slack-signing-secret")).not.toBeInTheDocument();
  });

  it("restores only the values Slack v0 prefilled when the scheme changes back", async () => {
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
    );
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    const scheme = screen.getByRole("combobox", {
      name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
    });
    const header = screen.getByRole("textbox", {
      name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER,
    });
    const eventKey = screen.getByRole("textbox", {
      name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
    });
    await userEvent.selectOptions(scheme, "slack_v0");
    await userEvent.clear(header);
    await userEvent.type(header, "X-Custom-Signature");
    await userEvent.selectOptions(scheme, "standard_webhooks");
    expect(header).toHaveValue("X-Custom-Signature");
    expect(eventKey).toHaveValue("type");
    expect(
      screen.getByLabelText(/AUTOMATION_SETUP\$CUSTOM_WEBHOOK_SECRET/),
    ).not.toBeRequired();
  });

  it("blocks blank Slack v0 signing secrets and resets the signature fields after create or cancel", async () => {
    let postCount = 0;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
      http.post("*/api/automation/v1/webhooks", () => {
        postCount += 1;
        return HttpResponse.json(webhook, { status: 201 });
      }),
    );
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Slack",
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: /AUTOMATIONS\$EVENTS\$SOURCE/ }),
      "slack",
    );
    await userEvent.selectOptions(
      screen.getByRole("combobox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
      }),
      "slack_v0",
    );
    const slackSecret = screen.getByLabelText(
      /AUTOMATIONS\$EVENTS\$SLACK_SIGNING_SECRET/,
    );
    expect(slackSecret).toBeRequired();
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    expect(slackSecret).toBeInvalid();
    expect(postCount).toBe(0);

    await userEvent.type(slackSecret, "slack-signing-secret");
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$CREATED_WITH_OWN_SECRET);
    expect(postCount).toBe(1);

    const expectDefaults = () => {
      expect(
        screen.getByRole("combobox", {
          name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
        }),
      ).toHaveValue("hmac_sha256_hex");
      expect(
        screen.getByRole("textbox", {
          name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER,
        }),
      ).toHaveValue("X-Signature-256");
      expect(
        screen.getByRole("textbox", {
          name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
        }),
      ).toHaveValue("type");
      expect(
        screen.getByLabelText(/AUTOMATION_SETUP\$CUSTOM_WEBHOOK_SECRET/),
      ).not.toBeRequired();
    };

    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    expectDefaults();
    await userEvent.selectOptions(
      screen.getByRole("combobox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
      }),
      "slack_v0",
    );
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.BUTTON$CANCEL }),
    );
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    expectDefaults();
  });

  it("shows server validation errors without creating a source", async () => {
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
      http.post("*/api/automation/v1/webhooks", () =>
        HttpResponse.json(
          {
            detail: [
              {
                loc: ["body", "source"],
                msg: "Source is reserved",
                type: "value_error",
              },
            ],
          },
          { status: 422 },
        ),
      ),
    );
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Issues",
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: /AUTOMATIONS\$EVENTS\$SOURCE/ }),
      "github",
    );
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Source is reserved",
    );
    expect(screen.queryByText("Issues")).not.toBeInTheDocument();
  });

  it("submits a supplied secret without displaying it after creation", async () => {
    let submitted: unknown;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
      http.post("*/api/automation/v1/webhooks", async ({ request }) => {
        submitted = await request.json();
        return HttpResponse.json(webhook, { status: 201 });
      }),
    );
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Issues",
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: /AUTOMATIONS\$EVENTS\$SOURCE/ }),
      "issues",
    );
    await userEvent.type(
      screen.getByLabelText(/AUTOMATION_SETUP\$CUSTOM_WEBHOOK_SECRET/),
      "customer-secret-value",
    );
    await userEvent.click(
      screen.getByRole("button", {
        name: I18nKey.AUTOMATIONS$EVENTS$ADD,
      }),
    );
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$CREATED_WITH_OWN_SECRET);
    expect(submitted).toMatchObject({
      webhook_secret: "customer-secret-value",
    });
    expect(screen.queryByText("customer-secret-value")).not.toBeInTheDocument();
  });

  it("clears the one-time secret when switching backend scope", async () => {
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [], total: 0 }),
      ),
      http.post("*/api/automation/v1/webhooks", () =>
        HttpResponse.json(
          { ...webhook, webhook_secret: "generated-signing-secret" },
          { status: 201 },
        ),
      ),
      http.get("*/api/organizations/org-1/me", () =>
        HttpResponse.json({
          org_id: "org-1",
          user_id: "user-1",
          role: "member",
          permissions: ["view_automations"],
        }),
      ),
    );
    setRegisteredBackends([localBackend, cloudBackend]);
    renderEvents();
    await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY);
    await userEvent.click(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    );
    await userEvent.type(
      screen.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Issues",
    );
    await userEvent.type(
      screen.getByRole("textbox", { name: /AUTOMATIONS\$EVENTS\$SOURCE/ }),
      "issues",
    );
    await userEvent.click(
      screen.getByRole("button", {
        name: I18nKey.AUTOMATIONS$EVENTS$ADD,
      }),
    );
    await screen.findByText("generated-signing-secret");

    act(() =>
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" }),
    );
    expect(
      screen.queryByText("generated-signing-secret"),
    ).not.toBeInTheDocument();
    expect(
      await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY),
    ).toBeInTheDocument();
  });

  it("lets view-only members list and copy without offering writes", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    server.use(
      http.get("*/api/organizations/org-1/me", () =>
        HttpResponse.json({
          org_id: "org-1",
          user_id: "user-1",
          role: "member",
          permissions: ["view_automations"],
        }),
      ),
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [webhook], total: 1 }),
      ),
    );
    renderEvents();
    expect(await screen.findByText("Issues")).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$COPY_URL }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.BUTTON$EDIT }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: I18nKey.BUTTON$DELETE }),
    ).not.toBeInTheDocument();
  });

  it("prefills edit, cancels without writing, and saves only changed fields", async () => {
    let source = webhook;
    const patches: unknown[] = [];
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [source], total: 1 }),
      ),
      http.patch(
        "*/api/automation/v1/webhooks/webhook-1",
        async ({ request }) => {
          const patch = (await request.json()) as Partial<typeof webhook>;
          patches.push(patch);
          source = { ...source, ...patch };
          return HttpResponse.json(source);
        },
      ),
    );
    renderEvents();
    const edit = await screen.findByRole("button", {
      name: I18nKey.BUTTON$EDIT,
    });
    await userEvent.click(edit);
    const dialog = within(screen.getByRole("dialog"));
    expect(dialog.getByDisplayValue(webhook.name)).toBeInTheDocument();
    expect(
      dialog.getByDisplayValue(webhook.event_key_expr),
    ).toBeInTheDocument();
    expect(
      dialog.getByDisplayValue(webhook.signature_header),
    ).toBeInTheDocument();
    expect(dialog.getByText(webhook.source)).toBeInTheDocument();
    expect(dialog.getByText(webhook.webhook_url)).toBeInTheDocument();
    // The test i18next mock renders keys, so resolve each term label through
    // the English translations: a label whose text needs interpolation values
    // the dialog does not pass would show a raw `{{...}}` placeholder.
    const terms = screen.getByRole("dialog").querySelectorAll("dt");
    expect(terms.length).toBeGreaterThan(0);
    terms.forEach((term) => {
      const english = englishText(term.textContent ?? "");
      expect(english).toBeTruthy();
      expect(english).not.toMatch(/\{\{/);
    });
    expect(dialog.getByRole("checkbox")).toBeChecked();
    await userEvent.click(
      dialog.getByRole("button", { name: I18nKey.BUTTON$CANCEL }),
    );
    expect(patches).toEqual([]);

    await userEvent.click(edit);
    const form = within(screen.getByRole("dialog"));
    await userEvent.clear(form.getByDisplayValue(webhook.name));
    await userEvent.type(
      form.getByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
      }),
      "Renamed issues",
    );
    await userEvent.click(form.getByRole("checkbox"));
    await userEvent.click(
      form.getByRole("button", { name: I18nKey.BUTTON$SAVE }),
    );
    expect(await screen.findByText("Renamed issues")).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$INACTIVE, { exact: false }),
    ).toBeInTheDocument();
    expect(patches).toEqual([{ name: "Renamed issues", enabled: false }]);
  });

  it("names the source on delete, cancels without writing, and retries a failed delete", async () => {
    let requests = 0;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({
          webhooks: requests < 2 ? [webhook] : [],
          total: requests < 2 ? 1 : 0,
        }),
      ),
      http.delete("*/api/automation/v1/webhooks/webhook-1", () => {
        requests += 1;
        return new HttpResponse(null, { status: requests === 1 ? 500 : 204 });
      }),
    );
    renderEvents();
    const open = await screen.findByRole("button", {
      name: I18nKey.BUTTON$DELETE,
    });
    await userEvent.click(open);
    expect(screen.getByRole("dialog")).toHaveTextContent(
      I18nKey.AUTOMATIONS$EVENTS$DELETE_CONFIRM_MESSAGE,
    );
    await userEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: I18nKey.AUTOMATIONS$CANCEL,
      }),
    );
    expect(requests).toBe(0);
    await userEvent.click(open);
    const confirm = within(screen.getByRole("dialog")).getByRole("button", {
      name: I18nKey.BUTTON$DELETE,
    });
    await userEvent.click(confirm);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      I18nKey.AUTOMATIONS$EVENTS$DELETE_ERROR,
    );
    expect(screen.getByText(webhook.name)).toBeInTheDocument();
    await userEvent.click(confirm);
    expect(
      await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$EMPTY),
    ).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it.each(["admin", "owner"])(
    "lets an Enterprise %s manage sources only in the active organization",
    async (role) => {
      const enterprise = {
        ...cloudBackend,
        host: "https://enterprise.example.com",
      };
      setRegisteredBackends([enterprise]);
      setActiveSelection({ backendId: enterprise.id, orgId: "org-1" });
      const writes: string[] = [];
      server.use(
        http.get("*/api/organizations/:orgId/me", ({ params }) =>
          HttpResponse.json({
            org_id: params.orgId,
            user_id: "user-1",
            role: params.orgId === "org-1" ? role : "member",
            permissions:
              params.orgId === "org-1"
                ? ["view_automations", "manage_automations"]
                : ["view_automations"],
          }),
        ),
        http.get("*/api/automation/v1/webhooks", ({ request }) =>
          HttpResponse.json({
            webhooks: [{ ...webhook, name: request.headers.get("X-Org-Id") }],
            total: 1,
          }),
        ),
        http.delete("*/api/automation/v1/webhooks/:id", ({ request }) => {
          writes.push(request.headers.get("X-Org-Id") ?? "missing");
          return new HttpResponse(null, { status: 204 });
        }),
      );
      renderEvents();
      expect(
        screen.queryByRole("button", { name: I18nKey.BUTTON$EDIT }),
      ).not.toBeInTheDocument();
      await screen.findByText("org-1");
      expect(
        screen.getByRole("button", { name: I18nKey.BUTTON$EDIT }),
      ).toBeInTheDocument();
      await userEvent.click(
        screen.getByRole("button", { name: I18nKey.BUTTON$DELETE }),
      );
      act(() =>
        setActiveSelection({ backendId: enterprise.id, orgId: "org-2" }),
      );
      await screen.findByText("org-2");
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      expect(
        screen.queryByRole("button", { name: I18nKey.BUTTON$EDIT }),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByRole("button", { name: I18nKey.BUTTON$DELETE }),
      ).not.toBeInTheDocument();
      expect(writes).toEqual([]);
    },
  );

  it.each(["edit", "delete"] as const)(
    "refreshes the list when a stale %s returns 404",
    async (action) => {
      let removed = false;
      const stale = () => {
        removed = true;
        return new HttpResponse(null, { status: 404 });
      };
      server.use(
        http.get("*/api/automation/v1/webhooks", () =>
          HttpResponse.json({
            webhooks: removed ? [] : [webhook],
            total: removed ? 0 : 1,
          }),
        ),
        http.patch("*/api/automation/v1/webhooks/:id", stale),
        http.delete("*/api/automation/v1/webhooks/:id", stale),
      );
      renderEvents();
      await userEvent.click(
        await screen.findByRole("button", {
          name: action === "edit" ? I18nKey.BUTTON$EDIT : I18nKey.BUTTON$DELETE,
        }),
      );
      const dialog = within(screen.getByRole("dialog"));
      if (action === "edit")
        await userEvent.click(dialog.getByRole("checkbox"));
      await userEvent.click(
        dialog.getByRole("button", {
          name: action === "edit" ? I18nKey.BUTTON$SAVE : I18nKey.BUTTON$DELETE,
        }),
      );
      expect(
        await screen.findByText(I18nKey.AUTOMATIONS$EVENTS$SOURCE_GONE),
      ).toBeInTheDocument();
      expect(screen.queryByText(webhook.name)).not.toBeInTheDocument();
    },
  );

  it("keeps edit input after validation fails and blocks another submit while saving", async () => {
    let rejectUpdate!: () => void;
    const pending = new Promise<void>((resolve) => {
      rejectUpdate = resolve;
    });
    let requests = 0;
    server.use(
      http.get("*/api/automation/v1/webhooks", () =>
        HttpResponse.json({ webhooks: [webhook], total: 1 }),
      ),
      http.patch("*/api/automation/v1/webhooks/:id", async () => {
        requests += 1;
        await pending;
        return HttpResponse.json(
          { detail: "Invalid event expression" },
          { status: 422 },
        );
      }),
    );
    renderEvents();
    await userEvent.click(
      await screen.findByRole("button", { name: I18nKey.BUTTON$EDIT }),
    );
    const dialog = within(screen.getByRole("dialog"));
    const expression = dialog.getByDisplayValue(webhook.event_key_expr);
    await userEvent.clear(expression);
    await userEvent.type(expression, "invalid!");
    const save = dialog.getByRole("button", { name: I18nKey.BUTTON$SAVE });
    await userEvent.dblClick(save);
    await waitFor(() => expect(requests).toBe(1));
    expect(save).toBeDisabled();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    rejectUpdate();
    expect(await dialog.findByRole("alert")).toHaveTextContent(
      "Invalid event expression",
    );
    expect(expression).toHaveValue("invalid!");
    expect(save).toBeEnabled();
  });

  it.each([403, 404])(
    "does not expose create controls when the service returns %i",
    async (status) => {
      server.use(
        http.get(
          "*/api/automation/v1/webhooks",
          () => new HttpResponse(null, { status }),
        ),
      );
      renderEvents();
      const alert = await screen.findByRole("alert");
      expect(alert).toHaveTextContent(
        status === 404
          ? I18nKey.AUTOMATIONS$EVENTS$UNSUPPORTED
          : I18nKey.AUTOMATIONS$EVENTS$FETCH_ERROR,
      );
      expect(
        screen.queryByRole("button", { name: I18nKey.AUTOMATIONS$EVENTS$ADD }),
      ).not.toBeInTheDocument();
    },
  );
});
