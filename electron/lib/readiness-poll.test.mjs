import http from "node:http";
import { describe, expect, it } from "vitest";

import { waitForAgentServer, waitForUrl } from "./readiness-poll.mjs";

describe("readiness-poll", () => {
  it("waitForUrl drains response bodies on both retry and success responses", async () => {
    const responses = [
      new Response("x".repeat(42_000), { status: 502 }),
      new Response("x".repeat(42_000), { status: 200 }),
    ];
    let idx = 0;
    await waitForUrl("http://127.0.0.1:8000/", 5000, 1, async () => responses[idx++]);
    expect(responses[0].bodyUsed).toBe(true);
    expect(responses[1].bodyUsed).toBe(true);
  });

  it("waitForAgentServer drains response bodies on retry and 200/401 responses", async () => {
    const responses = [
      new Response("bad gateway", { status: 502 }),
      new Response("unauthorized", { status: 401 }),
    ];
    let idx = 0;
    await waitForAgentServer(
      "http://127.0.0.1:8000/server_info",
      5000,
      1,
      async () => responses[idx++],
    );
    expect(responses[0].bodyUsed).toBe(true);
    expect(responses[1].bodyUsed).toBe(true);
  });

  it("waitForUrl completes cleanly against a Connection: close server sending a 42 kB body", async () => {
    let requests = 0;
    const server = http.createServer((_req, res) => {
      requests++;
      const status = requests === 1 ? 502 : 200;
      res.writeHead(status, { "content-length": 41959, connection: "close" });
      res.end(Buffer.alloc(41959, 97));
    });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const addr = server.address();
      const url = `http://127.0.0.1:${addr.port}/`;
      await waitForUrl(url, 5000, 10);
      expect(requests).toBe(2);
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
