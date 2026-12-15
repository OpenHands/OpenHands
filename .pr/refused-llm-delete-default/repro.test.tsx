// Repro for #20742, run by run.sh against a real agent-server (no API mocks).
// Skipped unless REPRO_AGENT_SERVER_URL is set, so `npm test` ignores it.
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import React from "react";
import { act, renderHook } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { server } from "#/mocks/node";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { useDeleteLlmProfile } from "#/hooks/mutation/use-delete-llm-profile";
import { launchConversation } from "#/hooks/mutation/resolve-conversation-launch";
import { ensureDefaultAgentProfileMigrated } from "#/hooks/use-migrate-default-agent-profile";

const host = process.env.REPRO_AGENT_SERVER_URL ?? "";

async function api(method: string, path: string, body?: unknown) {
  const response = await fetch(`${host}${path}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  return { status: response.status, json: text ? JSON.parse(text) : null };
}

const step = (message: string) => process.stdout.write(`${message}\n`);

describe.skipIf(!host)("#20742 refused LLM-profile delete", () => {
  beforeAll(() => {
    server.close();
    setRegisteredBackends([
      { id: "repro", name: "repro", host, apiKey: "", kind: "local" },
    ]);
    setActiveSelection({ backendId: "repro" });
  });
  afterAll(() => server.listen());

  it("keeps chats from `default` working", async () => {
    for (const name of ["A", "B"]) {
      await api("POST", `/api/profiles/${name}`, {
        llm: { model: "openai/gpt-4o-mini", api_key: "sk-fake" },
      });
    }
    await api("POST", "/api/profiles/A/activate");
    const queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    // Canvas runs this once when the backend becomes active.
    await ensureDefaultAgentProfileMigrated(queryClient, "repro");
    const seeded = (await api("GET", "/api/agent-profiles/default")).json
      .profile;
    const { id, name, revision, ...editable } = seeded;
    // What a Save in the agent editor stores for `default`.
    await api("POST", "/api/agent-profiles/default", {
      ...editable,
      llm_profile_ref: "A",
      available_llm_profile_refs: ["A"],
    });
    await api("POST", "/api/agent-profiles/reviewer", {
      agent_kind: "openhands",
      llm_profile_ref: "A",
    });

    const wrapper = ({ children }: { children: React.ReactNode }) =>
      React.createElement(
        QueryClientProvider,
        { client: queryClient },
        children,
      );
    const { result } = renderHook(() => useDeleteLlmProfile(), { wrapper });

    let deleteError = "";
    await act(async () => {
      await result.current.mutateAsync("A").catch((error: Error) => {
        deleteError = error.message;
      });
    });
    step(`delete LLM profile A -> refused: ${deleteError}`);

    const llm = (await api("GET", "/api/profiles")).json;
    const dflt = (await api("GET", "/api/agent-profiles/default")).json.profile;
    step(
      `active LLM profile: ${llm.active_profile}; default: llm_profile_ref=` +
        `${dflt.llm_profile_ref} available=${JSON.stringify(dflt.available_llm_profile_refs)}`,
    );

    let launchError = "";
    let conversation = "";
    try {
      const task = await launchConversation(
        { queryClient, backendId: "repro", orgId: null, isCloud: false },
        {},
      );
      conversation = task.app_conversation_id ?? task.id ?? "started";
    } catch (error) {
      launchError = (error as Error).message;
    }
    step(
      launchError
        ? `new chat from default -> FAILED: ${launchError}`
        : `new chat from default -> ok (${conversation})`,
    );

    expect(deleteError).toContain("referenced by");
    expect(dflt.available_llm_profile_refs).toEqual(["A"]);
    expect(launchError).toBe("");
  });
});
