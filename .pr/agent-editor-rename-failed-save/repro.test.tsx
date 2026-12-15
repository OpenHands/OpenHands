// Repro for #20743, run by run.sh against a real agent-server. The Agents page
// and every request are real, except that the save after the rename is dropped
// once, like a lost connection. Skipped unless REPRO_AGENT_SERVER_URL is set.
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import AgentProfilesSettingsRoute from "#/routes/agent-profiles-settings";

const host = process.env.REPRO_AGENT_SERVER_URL ?? "";

async function api(method: string, path: string, body?: unknown) {
  const response = await fetch(`${host}${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return response.json();
}

const step = (message: string) => process.stdout.write(`${message}\n`);

describe.skipIf(!host)("#20743 rename then a failed save", () => {
  beforeAll(() => {
    server.resetHandlers(
      http.post(
        `${host}/api/agent-profiles/my-agent-renamed`,
        () => HttpResponse.error(),
        { once: true },
      ),
    );
    setRegisteredBackends([
      { id: "repro", name: "repro", host, apiKey: "", kind: "local" },
    ]);
    setActiveSelection({ backendId: "repro" });
  });
  afterAll(() => server.resetHandlers());

  it("lets the user save again under the new name", async () => {
    for (const name of ["A", "B"]) {
      await api("POST", `/api/profiles/${name}`, {
        llm: { model: "openai/gpt-4o-mini", api_key: "sk-fake" },
      });
    }
    await api("POST", "/api/profiles/A/activate");
    await api("POST", "/api/agent-profiles/my-agent", {
      agent_kind: "openhands",
      llm_profile_ref: "A",
      available_llm_profile_refs: ["A"],
    });

    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={["/agents"]}>
          <AgentProfilesSettingsRoute />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const user = userEvent.setup();
    const rows = await screen.findAllByTestId(
      "agent-profile-row",
      {},
      { timeout: 15000 },
    );
    const row = rows.find((r) => r.querySelector('[title="my-agent"]'));
    await user.click(within(row!).getByTestId("agent-profile-edit"));
    const input = await screen.findByTestId(
      "agent-profile-name-input",
      {},
      { timeout: 15000 },
    );
    await user.clear(input);
    await user.type(input, "my-agent-renamed");
    await user.click(
      await screen.findByTestId("agent-profile-available-llm-B"),
    );
    const save = screen.getByTestId("save-agent-profile-btn");
    await user.click(save);

    await waitFor(
      async () => {
        const body = await api("GET", "/api/agent-profiles");
        const names = body.profiles.map((p: { name: string }) => p.name);
        expect(names).toContain("my-agent-renamed");
      },
      { timeout: 15000 },
    );
    await waitFor(() => expect(save).toHaveAttribute("aria-busy", "false"));
    const stored = (await api("GET", "/api/agent-profiles/my-agent-renamed"))
      .profile;
    step(
      `after rename + dropped save: stored my-agent-renamed available=${JSON.stringify(stored.available_llm_profile_refs)}; ` +
        `name field aria-invalid=${input.getAttribute("aria-invalid")}; ` +
        `Save disabled=${(save as HTMLButtonElement).disabled}`,
    );

    expect(input).toHaveAttribute("aria-invalid", "false");
    expect(save).toBeEnabled();
    await user.click(save);
    await waitFor(
      async () => {
        const again = (await api("GET", "/api/agent-profiles/my-agent-renamed"))
          .profile;
        expect(again.available_llm_profile_refs).toEqual(["A", "B"]);
      },
      { timeout: 15000 },
    );
    step('second Save -> stored my-agent-renamed available=["A","B"]');
  }, 60000);
});
