import { describe, expect, it } from "vitest";
import {
  getBaseUrlHostname,
  isLocalEndpointBaseUrl,
  isProviderDefaultBaseUrl,
  normalizeBaseUrl,
} from "./llm-base-url";

describe("normalizeBaseUrl", () => {
  it("keeps origin and path but drops a trailing slash", () => {
    expect(normalizeBaseUrl("https://api.openai.com/v1/")).toBe(
      "https://api.openai.com/v1",
    );
  });

  it("trims an unparsable value", () => {
    expect(normalizeBaseUrl("  http://gpu-box:8000/v1/  ")).toBe(
      "http://gpu-box:8000/v1",
    );
  });
});

describe("isProviderDefaultBaseUrl", () => {
  it("recognizes a provider's documented default endpoint", () => {
    expect(
      isProviderDefaultBaseUrl("openai/gpt-4o", "https://api.openai.com/v1"),
    ).toBe(true);
  });

  it("treats any other endpoint as a custom endpoint", () => {
    expect(
      isProviderDefaultBaseUrl("openai/gpt-4o", "http://localhost:8000/v1"),
    ).toBe(false);
    expect(
      isProviderDefaultBaseUrl("anthropic/claude-opus", "https://llm.example"),
    ).toBe(false);
  });
});

describe("getBaseUrlHostname", () => {
  it("parses hosts with and without a scheme", () => {
    expect(getBaseUrlHostname("http://localhost:11434/v1")).toBe("localhost");
    expect(getBaseUrlHostname("ollama:11434")).toBe("ollama");
    expect(getBaseUrlHostname("http://[::1]:8000/v1")).toBe("[::1]");
  });

  it("returns null for an empty value", () => {
    expect(getBaseUrlHostname("   ")).toBeNull();
  });
});

describe("isLocalEndpointBaseUrl", () => {
  it.each([
    "http://localhost:11434/v1",
    "http://127.0.0.1:8000/v1",
    "http://10.0.0.4:8000/v1",
    "http://192.168.1.20:11434",
    "http://172.16.0.9/v1",
    "http://gpu-box:8000/v1",
    "http://ollama.internal/v1",
    "http://host.docker.internal:11434/v1",
    "http://[::1]:8000/v1",
  ])("treats %s as a local endpoint", (baseUrl) => {
    expect(isLocalEndpointBaseUrl(baseUrl)).toBe(true);
  });

  it.each([
    "https://api.openai.com/v1",
    "https://api.anthropic.com",
    "https://openrouter.ai/api/v1",
    null,
    undefined,
    "",
  ])("does not treat %s as a local endpoint", (baseUrl) => {
    expect(isLocalEndpointBaseUrl(baseUrl)).toBe(false);
  });
});
