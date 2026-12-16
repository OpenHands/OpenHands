import { AxiosError, AxiosHeaders } from "axios";
import { describe, expect, it } from "vitest";
import { getGitLabRelayRefusalCode } from "#/utils/gitlab-relay-error";

const httpError = (status: number, response: unknown) =>
  Object.assign(new Error(`HTTP request failed (${status})`), {
    name: "HttpError",
    status,
    response,
  });

describe("getGitLabRelayRefusalCode", () => {
  it.each([403, 409, 422, 503])(
    "reads a coded Enterprise relay refusal on a %i",
    (status) => {
      expect(
        getGitLabRelayRefusalCode(
          httpError(status, {
            detail: { code: "gitlab_relay_unavailable", message: "Down" },
          }),
        ),
      ).toBe("gitlab_relay_unavailable");
    },
  );

  it("reads a coded refusal from an axios error body", () => {
    const error = new AxiosError("Request failed", "ERR_BAD_RESPONSE");
    error.response = {
      status: 503,
      statusText: "Service Unavailable",
      headers: {},
      config: { headers: new AxiosHeaders() },
      data: { detail: { code: "gitlab_relay_unavailable" } },
    };
    expect(getGitLabRelayRefusalCode(error)).toBe("gitlab_relay_unavailable");
  });

  it.each([
    { name: "an ordinary 401", error: httpError(401, { detail: "Expired" }) },
    {
      name: "a 422 validation array",
      error: httpError(422, { detail: [{ loc: ["body"], msg: "Bad" }] }),
    },
    { name: "an uncoded 503", error: httpError(503, undefined) },
    {
      name: "another detail code",
      error: httpError(403, { detail: { code: "org_suspended" } }),
    },
    {
      name: "a relay code outside detail",
      error: httpError(403, { code: "gitlab_relay_unavailable" }),
    },
    { name: "a network error", error: new Error("Network Error") },
    { name: "a non-error", error: "gitlab_relay_unavailable" },
  ])("ignores $name", ({ error }) => {
    expect(getGitLabRelayRefusalCode(error)).toBeNull();
  });
});
