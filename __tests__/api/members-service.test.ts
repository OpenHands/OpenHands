import { describe, expect, it, vi } from "vitest";
import {
  membersService,
  MembersServiceError,
} from "#/api/members-service/members-service.api";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });

describe("membersService", () => {
  it("reads with the session cookie and no CSRF header", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(json({ members: [] }));

    await membersService.listMembers(fetchImpl);

    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe("/auth/members");
    expect(init.method).toBe("GET");
    expect(init.credentials).toBe("same-origin");
    expect(init.headers).not.toHaveProperty("X-OH-Auth");
  });

  it("sends X-OH-Auth on every change, so another site cannot make one", async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValueOnce(json({ id: "m 1" }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(json({ invite: {}, url: "u" }, 201))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));

    await membersService.updateMember("m 1", { role: "read" }, fetchImpl);
    await membersService.revokeMemberSessions("m1", fetchImpl);
    await membersService.createInvite(
      { role: "read", for_provider: "google", for_subject: "a@b.c" },
      fetchImpl,
    );
    await membersService.revokeInvite("i1", fetchImpl);

    expect(
      fetchImpl.mock.calls.map(([url, init]) => [url, init.method]),
    ).toEqual([
      ["/auth/members/m%201", "PATCH"],
      ["/auth/members/m1/sessions/revoke", "POST"],
      ["/auth/invites", "POST"],
      ["/auth/invites/i1", "DELETE"],
    ]);
    for (const [, init] of fetchImpl.mock.calls) {
      expect(init.headers["X-OH-Auth"]).toBe("1");
    }
    expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toEqual({
      role: "read",
    });
  });

  it("raises the host's error code and message", async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValue(
        json(
          { error: { code: "last_writer", message: "keep one writer" } },
          409,
        ),
      );

    const failure = membersService.updateMember(
      "m1",
      { role: "read" },
      fetchImpl,
    );

    await expect(failure).rejects.toBeInstanceOf(MembersServiceError);
    await expect(failure).rejects.toMatchObject({
      status: 409,
      code: "last_writer",
      message: "keep one writer",
    });
  });

  it("tells a signed-out browser apart from a host without member sign-in", async () => {
    const signedOut = vi
      .fn()
      .mockResolvedValue(
        json({ error: { code: "unauthenticated", message: "" } }, 401),
      );
    // A Canvas without the auth module serves its index page for /auth/me.
    const noAuthModule = vi.fn().mockResolvedValue(
      new Response("<!doctype html>", {
        status: 200,
        headers: { "Content-Type": "text/html" },
      }),
    );

    expect(await membersService.getMemberSession(signedOut)).toEqual({
      signInAvailable: true,
      member: null,
    });
    expect(await membersService.getMemberSession(noAuthModule)).toEqual({
      signInAvailable: false,
      member: null,
    });
  });

  it("keeps any other failure an error, so a cached member survives a bad refresh", async () => {
    const unavailable = vi
      .fn()
      .mockResolvedValue(json({ error: { code: "", message: "down" } }, 503));

    await expect(
      membersService.getMemberSession(unavailable),
    ).rejects.toMatchObject({ status: 503 });
  });

  it("answers null for a GitHub login with no account", async () => {
    const fetchImpl = vi
      .fn()
      .mockResolvedValue(json({ error: { code: "not_found" } }, 404));

    expect(
      await membersService.lookupGitHubUser("nobody", fetchImpl),
    ).toBeNull();
    expect(fetchImpl.mock.calls[0][0]).toBe("/auth/github/users/nobody");
  });
});
