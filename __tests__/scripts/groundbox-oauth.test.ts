// @vitest-environment node
import { createHash } from "node:crypto";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { server as mswServer } from "#/mocks/node";

import {
  GROUNDBOX_REDIRECT_URI,
  buildAuthorizeUrl,
  createPkcePair,
  exchangeCode,
  registerClient,
  revokeKey,
  signInWithGroundbox,
} from "../../scripts/groundbox-oauth.mjs";

// The sign-in tests make real loopback requests to the callback listener.
beforeAll(() => mswServer.close());
afterAll(() => mswServer.listen({ onUnhandledFrame: "bypass" }));

const ORIGIN = "https://api.groundbox.test";
const KEY = "gbx_live_key";

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** A token endpoint that records what it was sent. */
function fakeTokenEndpoint(response = json({ access_token: KEY })) {
  const calls: { url: string; body: URLSearchParams }[] = [];
  const fetchImpl = vi.fn(async (url: URL | string, init?: RequestInit) => {
    calls.push({
      url: String(url),
      body: new URLSearchParams(String(init?.body ?? "")),
    });
    return response.clone();
  });
  return { calls, fetchImpl: fetchImpl as unknown as typeof fetch };
}

/** Plays the browser: follows the consent redirect back with these params. */
function browserReturning(params: Record<string, string> | "echo-state") {
  const opened: string[] = [];
  const openExternal = async (url: string) => {
    opened.push(url);
    const authorize = new URL(url);
    const callback = new URL(authorize.searchParams.get("redirect_uri")!);
    const state = authorize.searchParams.get("state")!;
    const query =
      params === "echo-state"
        ? { code: "code-1", state }
        : { state, ...params };
    for (const [k, v] of Object.entries(query)) callback.searchParams.set(k, v);
    // Not awaited: the listener answers while the sign-in is waiting.
    void fetch(callback);
  };
  return { opened, openExternal };
}

describe("PKCE", () => {
  it("derives the S256 challenge from the verifier", () => {
    const { verifier, challenge } = createPkcePair();
    expect(verifier).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(challenge).toBe(
      createHash("sha256").update(verifier).digest("base64url"),
    );
  });
});

describe("buildAuthorizeUrl", () => {
  it("asks for a code with PKCE and only the sandbox scopes", () => {
    const url = new URL(
      buildAuthorizeUrl({
        clientId: "client-1",
        redirectUri: "http://127.0.0.1:5000/callback",
        state: "s",
        codeChallenge: "c",
        origin: ORIGIN,
      }),
    );
    expect(url.origin + url.pathname).toBe(`${ORIGIN}/oauth/authorize`);
    expect(Object.fromEntries(url.searchParams)).toEqual({
      response_type: "code",
      client_id: "client-1",
      redirect_uri: "http://127.0.0.1:5000/callback",
      scope: "sandboxes:read sandboxes:write",
      state: "s",
      code_challenge: "c",
      code_challenge_method: "S256",
    });
  });

  it("opens on sign-up for new users", () => {
    const url = new URL(
      buildAuthorizeUrl({
        clientId: "c",
        redirectUri: "r",
        state: "s",
        codeChallenge: "c",
        signUp: true,
      }),
    );
    expect(url.searchParams.get("prompt")).toBe("create");
  });
});

describe("registerClient", () => {
  it("registers a public client with the port-less loopback redirect", async () => {
    const fetchImpl = vi.fn(async () => json({ client_id: "dyn-1" }));
    await expect(
      registerClient({ fetchImpl: fetchImpl as never, origin: ORIGIN }),
    ).resolves.toBe("dyn-1");
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [
      URL,
      RequestInit,
    ];
    expect(String(url)).toBe(`${ORIGIN}/oauth/register`);
    expect(JSON.parse(String(init.body))).toMatchObject({
      client_name: "OpenHands Agent Canvas",
      redirect_uris: [GROUNDBOX_REDIRECT_URI],
      token_endpoint_auth_method: "none",
    });
  });

  it("reports the OAuth error code, not the server's text", async () => {
    const fetchImpl = async () =>
      json({ error: "invalid_redirect_uri", error_description: "secret" }, 400);
    await expect(
      registerClient({ fetchImpl: fetchImpl as never, origin: ORIGIN }),
    ).rejects.toThrow(/invalid_redirect_uri/);
  });
});

describe("exchangeCode", () => {
  it("refuses a token that is not a Groundbox API key", async () => {
    const { fetchImpl } = fakeTokenEndpoint(json({ access_token: "jwt" }));
    await expect(
      exchangeCode({
        clientId: "c",
        code: "x",
        verifier: "v",
        redirectUri: "r",
        fetchImpl,
        origin: ORIGIN,
      }),
    ).rejects.toThrow("Groundbox returned no API key.");
  });
});

describe("signInWithGroundbox", () => {
  it("returns the key from the code the loopback redirect carries", async () => {
    const { calls, fetchImpl } = fakeTokenEndpoint();
    const browser = browserReturning("echo-state");

    const key = await signInWithGroundbox({
      clientId: "client-1",
      openExternal: browser.openExternal,
      fetchImpl,
      origin: ORIGIN,
    });

    expect(key).toBe(KEY);
    const authorize = new URL(browser.opened[0]);
    const redirectUri = authorize.searchParams.get("redirect_uri")!;
    expect(redirectUri).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/callback$/);
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(`${ORIGIN}/oauth/token`);
    const sent = Object.fromEntries(calls[0].body);
    expect(sent).toMatchObject({
      grant_type: "authorization_code",
      code: "code-1",
      client_id: "client-1",
      redirect_uri: redirectUri,
    });
    // The verifier matches the challenge the browser was sent.
    expect(
      createHash("sha256").update(sent.code_verifier).digest("base64url"),
    ).toBe(authorize.searchParams.get("code_challenge"));
  });

  it("rejects when the user declines", async () => {
    const { calls, fetchImpl } = fakeTokenEndpoint();
    await expect(
      signInWithGroundbox({
        clientId: "c",
        openExternal: browserReturning({ error: "access_denied" }).openExternal,
        fetchImpl,
        origin: ORIGIN,
      }),
    ).rejects.toThrow("Groundbox sign-in was cancelled.");
    expect(calls).toHaveLength(0);
  });

  it("ignores a callback with another state, then times out", async () => {
    const { calls, fetchImpl } = fakeTokenEndpoint();
    await expect(
      signInWithGroundbox({
        clientId: "c",
        openExternal: browserReturning({ code: "c", state: "forged" })
          .openExternal,
        fetchImpl,
        origin: ORIGIN,
        timeoutMs: 300,
      }),
    ).rejects.toThrow("Timed out waiting for Groundbox sign-in.");
    expect(calls).toHaveLength(0);
  });
});

describe("revokeKey", () => {
  it("posts the key to the revocation endpoint and swallows failures", async () => {
    const fetchImpl = vi.fn(async () => {
      throw new Error("offline");
    });
    await expect(
      revokeKey({
        key: KEY,
        clientId: "c",
        fetchImpl: fetchImpl as never,
        origin: ORIGIN,
      }),
    ).resolves.toBeUndefined();
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [
      URL,
      RequestInit,
    ];
    expect(String(url)).toBe(`${ORIGIN}/oauth/revoke`);
    expect(Object.fromEntries(new URLSearchParams(String(init.body)))).toEqual({
      token: KEY,
      client_id: "c",
    });
  });
});
