// @vitest-environment node
import { describe, expect, it, vi } from "vitest";

import {
  GroundboxApiError,
  createGroundboxClient,
  launchAgentServer,
} from "../../scripts/groundbox-api.mjs";

const API = "https://api.groundbox.test/v1";
const HOST = "https://abc-8000.groundbox.page";
const KEY = "gbx_test";

interface Call {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: unknown;
}

type Handler = (call: Call) => Response | undefined;

function json(
  body: unknown,
  status = 200,
  headers: Record<string, string> = {},
) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/**
 * A fake Groundbox. `overrides` answer first (return undefined to fall
 * through); the defaults create a queued sandbox that is running on the
 * first read.
 */
function fakeGroundbox(overrides: Handler[] = []) {
  const calls: Call[] = [];
  const fetchImpl = vi.fn(async (url: string, init: RequestInit = {}) => {
    if (url === `${HOST}/health`) return new Response("ok");
    const call: Call = {
      method: init.method ?? "GET",
      path: url.slice(API.length),
      headers: (init.headers ?? {}) as Record<string, string>,
      body: init.body ? JSON.parse(String(init.body)) : undefined,
    };
    calls.push(call);
    for (const handler of overrides) {
      const response = handler(call);
      if (response) return response;
    }
    const key = `${call.method} ${call.path}`;
    if (key === "POST /sandboxes")
      return json({ id: "sbx_1", status: "queued" });
    if (key === "GET /sandboxes/sbx_1")
      return json({ id: "sbx_1", status: "running" });
    if (key === "POST /sandboxes/sbx_1/commands")
      return json({ exec_id: "exe_1" });
    if (key === "POST /sandboxes/sbx_1/previews")
      return json({ url: `${HOST}/` });
    if (key === "DELETE /sandboxes/sbx_1") return json({ status: "stopped" });
    return json({ error: { code: "not_found" } }, 404);
  });
  const client = createGroundboxClient({
    getApiKey: () => KEY,
    baseUrl: API,
    fetchImpl: fetchImpl as unknown as typeof fetch,
    sleep: async () => {},
  });
  return { calls, client, fetchImpl: fetchImpl as unknown as typeof fetch };
}

const launch = (gb: ReturnType<typeof fakeGroundbox>) =>
  launchAgentServer({
    client: gb.client,
    image: "ghcr.io/openhands/agent-server:1.66.0-python",
    fetchImpl: gb.fetchImpl,
    sleep: async () => {},
  });

describe("launchAgentServer", () => {
  it("starts the server as the image's user behind a session key", async () => {
    const gb = fakeGroundbox();

    const result = await launch(gb);

    expect(result).toEqual({
      sandboxId: "sbx_1",
      host: HOST,
      sessionApiKey: expect.stringMatching(/^[0-9a-f]{48}$/),
    });
    const create = gb.calls[0];
    expect(create.headers.Authorization).toBe(`Bearer ${KEY}`);
    expect(create.headers["Idempotency-Key"]).toBeTruthy();
    expect(create.body).toMatchObject({
      image: "ghcr.io/openhands/agent-server:1.66.0-python",
      on_timeout: "pause",
      wake_on_request: true,
      metadata: { created_by: "openhands-agent-canvas" },
    });
    const command = gb.calls.find((c) => c.path.endsWith("/commands"))!;
    const body = command.body as {
      args: string[];
      cwd: string;
      env: Record<string, string>;
    };
    expect(body.args.slice(0, 5)).toEqual([
      "runuser",
      "-u",
      "openhands",
      "--",
      "/usr/local/bin/openhands-agent-server",
    ]);
    expect(body.cwd).toBe("/");
    expect(body.env.OH_SESSION_API_KEYS_0).toBe(result.sessionApiKey);
    expect(body.env.OH_SECRET_KEY).toMatch(/^[0-9a-f]{64}$/);
    const preview = gb.calls.find((c) => c.path.endsWith("/previews"))!;
    expect(preview.body).toEqual({ port: 8000, public: true });
  });

  it("deletes the sandbox when the server cannot be started", async () => {
    const gb = fakeGroundbox([
      (c) =>
        c.path.endsWith("/commands") ? json({ error: {} }, 500) : undefined,
    ]);

    await expect(launch(gb)).rejects.toBeInstanceOf(GroundboxApiError);

    expect(gb.calls.at(-1)).toMatchObject({
      method: "DELETE",
      path: "/sandboxes/sbx_1",
    });
  });

  it("deletes a sandbox that failed while starting", async () => {
    const gb = fakeGroundbox([
      (c) =>
        c.method === "GET"
          ? json({ id: "sbx_1", status: "failed" })
          : undefined,
    ]);

    await expect(launch(gb)).rejects.toThrow(/failed before it was ready/);
    expect(gb.calls.some((c) => c.method === "DELETE")).toBe(true);
  });
});

describe("createGroundboxClient", () => {
  it("retries a 429 with the same idempotency key", async () => {
    let limited = true;
    const gb = fakeGroundbox([
      (c) => {
        if (c.path === "/sandboxes" && limited) {
          limited = false;
          return json({ error: { code: "rate_limited" } }, 429, {
            "Retry-After": "1",
          });
        }
        return undefined;
      },
    ]);

    await gb.client.createSandbox({ image: "x" }, "idem-1");

    const creates = gb.calls.filter((c) => c.path === "/sandboxes");
    expect(creates).toHaveLength(2);
    expect(creates.map((c) => c.headers["Idempotency-Key"])).toEqual([
      "idem-1",
      "idem-1",
    ]);
  });

  it("does not repeat a command start after a gateway error", async () => {
    const gb = fakeGroundbox([
      (c) =>
        c.path.endsWith("/commands") ? json({ error: {} }, 502) : undefined,
    ]);

    await expect(gb.client.startCommand("sbx_1", {})).rejects.toMatchObject({
      status: 502,
    });
    expect(gb.calls.filter((c) => c.path.endsWith("/commands"))).toHaveLength(
      1,
    );
  });

  it("explains trial limits without echoing Groundbox's text", async () => {
    const gb = fakeGroundbox([
      () =>
        json(
          {
            error: {
              code: "trial_credit_exhausted",
              message: "echoed request body",
            },
          },
          402,
        ),
    ]);

    const error = await gb.client.getSandbox("sbx_1").catch((e) => e);

    expect(error.message).toMatch(/free credit is used up/);
    expect(error.message).not.toMatch(/echoed/);
  });

  it("treats deleting a sandbox that is already gone as done", async () => {
    const gb = fakeGroundbox();
    await expect(gb.client.deleteSandbox("sbx_gone")).resolves.toBeUndefined();
  });

  it("refuses to call Groundbox when signed out", async () => {
    const client = createGroundboxClient({ getApiKey: () => null });
    await expect(client.getSandbox("sbx_1")).rejects.toMatchObject({
      status: 401,
    });
  });
});
