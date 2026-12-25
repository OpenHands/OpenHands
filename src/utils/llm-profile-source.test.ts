import { describe, expect, it } from "vitest";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { ProviderConnection } from "#/api/provider-connections-service/provider-connections-service.api";
import {
  buildLlmProfileSource,
  buildLlmProfileSources,
  findAmbiguousModels,
  indexProviderConnections,
} from "./llm-profile-source";

function profile(
  name: string,
  model: string | null,
  extra: Partial<ProfileInfo> = {},
): ProfileInfo {
  return {
    name,
    model,
    base_url: null,
    api_key_set: true,
    ...extra,
  };
}

function connection(
  id: string,
  displayName: string,
  extra: Partial<ProviderConnection> = {},
): ProviderConnection {
  return {
    id,
    display_name: displayName,
    provider: "openai",
    base_url: null,
    api_key_set: true,
    created_at: 0,
    updated_at: 0,
    ...extra,
  };
}

const WORK = connection("conn-work", "Work Anthropic", {
  provider: "anthropic",
});
const PERSONAL = connection("conn-personal", "Personal Anthropic", {
  provider: "anthropic",
});
const HOME = connection("conn-home", "Home Ollama", {
  provider: "custom",
  base_url: "http://localhost:11434/v1",
});

describe("findAmbiguousModels", () => {
  const byId = indexProviderConnections([WORK, PERSONAL]);

  it("collects models exposed through two differently named connections", () => {
    const ambiguous = findAmbiguousModels(
      [
        profile("claude-work", "anthropic/claude-opus", {
          provider_connection_id: WORK.id,
        }),
        profile("claude-home", "anthropic/claude-opus", {
          provider_connection_id: PERSONAL.id,
        }),
      ],
      byId,
    );

    expect([...ambiguous]).toEqual(["anthropic/claude-opus"]);
  });

  it("ignores a duplicate model behind the same connection", () => {
    const ambiguous = findAmbiguousModels(
      [
        profile("a", "openai/gpt-4o", { provider_connection_id: WORK.id }),
        profile("b", "openai/gpt-4o", { provider_connection_id: WORK.id }),
      ],
      byId,
    );

    expect(ambiguous.size).toBe(0);
  });

  it("ignores distinct models", () => {
    const ambiguous = findAmbiguousModels(
      [
        profile("a", "openai/gpt-4o", { provider_connection_id: WORK.id }),
        profile("b", "anthropic/claude-opus", {
          provider_connection_id: PERSONAL.id,
        }),
      ],
      byId,
    );

    expect(ambiguous.size).toBe(0);
  });
});

describe("buildLlmProfileSource", () => {
  const options = {
    connectionsById: indexProviderConnections([WORK, PERSONAL, HOME]),
    connectionsLoaded: true,
    ambiguousModels: new Set<string>(),
  };

  it("names the hosted provider of a connection-linked profile", () => {
    const source = buildLlmProfileSource(
      profile("claude-work", "anthropic/claude-opus", {
        provider_connection_id: WORK.id,
      }),
      options,
    );

    expect(source).toMatchObject({
      kind: "hosted",
      provider: "anthropic",
      providerLabel: "Anthropic",
      connectionName: "Work Anthropic",
      connectionBroken: false,
      apiKeyMissing: false,
      showConnectionName: false,
      missing: false,
    });
  });

  it("falls back to the model's provider prefix for an unlinked profile", () => {
    const source = buildLlmProfileSource(
      profile("fast", "openai/gpt-4o-mini"),
      options,
    );

    expect(source).toMatchObject({
      kind: "hosted",
      providerLabel: "OpenAI",
      connectionId: null,
      connectionName: null,
    });
  });

  it("presents a custom-provider connection as a local source", () => {
    const source = buildLlmProfileSource(
      profile("llama", "openai/llama-3", {
        provider_connection_id: HOME.id,
      }),
      options,
    );

    expect(source).toMatchObject({
      kind: "local",
      providerLabel: null,
      connectionName: "Home Ollama",
    });
  });

  it("presents an own local base_url as a local source", () => {
    const source = buildLlmProfileSource(
      profile("vllm", "llama-3-70b", { base_url: "http://10.0.0.4:8000/v1" }),
      options,
    );

    expect(source).toMatchObject({ kind: "local", providerLabel: null });
  });

  it("identifies a profile without any source information", () => {
    const source = buildLlmProfileSource(profile("bare", "llama-3-70b"), {
      ...options,
      connectionsById: {},
    });

    expect(source).toMatchObject({
      kind: "unknown",
      provider: null,
      providerLabel: null,
    });
  });

  it("flags a linked connection that no longer exists", () => {
    const source = buildLlmProfileSource(
      profile("claude-work", "anthropic/claude-opus", {
        provider_connection_id: WORK.id,
        provider_connection_broken: true,
      }),
      { ...options, connectionsById: {}, connectionsLoaded: true },
    );

    expect(source.connectionBroken).toBe(true);
  });

  it("does not call a connection broken before its list has loaded", () => {
    const source = buildLlmProfileSource(
      profile("claude-work", "anthropic/claude-opus", {
        provider_connection_id: WORK.id,
      }),
      { ...options, connectionsById: {}, connectionsLoaded: false },
    );

    expect(source.connectionBroken).toBe(false);
  });

  it("reports a missing key from the connection, not the linked profile", () => {
    const noKey = connection("conn-nokey", "No Key", {
      provider: "openai",
      api_key_set: false,
    });

    expect(
      buildLlmProfileSource(
        profile("linked", "openai/gpt-4o", {
          provider_connection_id: noKey.id,
          api_key_set: false,
        }),
        { ...options, connectionsById: indexProviderConnections([noKey]) },
      ).apiKeyMissing,
    ).toBe(true);

    // The profile has no inline key because the connection holds it.
    expect(
      buildLlmProfileSource(
        profile("linked", "openai/gpt-4o", {
          provider_connection_id: WORK.id,
          api_key_set: false,
        }),
        options,
      ).apiKeyMissing,
    ).toBe(false);
  });

  it("never calls a server-credentialed OpenHands route a missing key", () => {
    expect(
      buildLlmProfileSource(
        profile("oh", "openhands/gpt-5", { api_key_set: false }),
        options,
      ).apiKeyMissing,
    ).toBe(false);
  });

  it("shows the connection name only for ambiguous models", () => {
    const linked = profile("claude-work", "anthropic/claude-opus", {
      provider_connection_id: WORK.id,
    });

    expect(
      buildLlmProfileSource(linked, {
        ...options,
        ambiguousModels: new Set(["anthropic/claude-opus"]),
      }).showConnectionName,
    ).toBe(true);
    expect(buildLlmProfileSource(linked, options).showConnectionName).toBe(
      false,
    );
  });
});

describe("buildLlmProfileSources", () => {
  it("indexes every listed profile and adds a missing active profile", () => {
    const profiles = [
      profile("claude-work", "anthropic/claude-opus", {
        provider_connection_id: WORK.id,
      }),
      profile("claude-home", "anthropic/claude-opus", {
        provider_connection_id: PERSONAL.id,
      }),
    ];

    const sources = buildLlmProfileSources(profiles, [WORK, PERSONAL], {
      name: "deleted",
      model: "anthropic/claude-opus",
    });

    expect(Object.keys(sources).sort()).toEqual([
      "claude-home",
      "claude-work",
      "deleted",
    ]);
    expect(sources["claude-work"].showConnectionName).toBe(true);
    expect(sources["claude-home"].showConnectionName).toBe(true);
    expect(sources.deleted).toMatchObject({
      missing: true,
      kind: "unknown",
      model: "anthropic/claude-opus",
    });
  });

  it("marks a listed placeholder for a missing profile as missing without duplicating it", () => {
    const sources = buildLlmProfileSources(
      [profile("fast", "openai/gpt-4o-mini")],
      [],
      { name: "fast", model: "openai/gpt-4o-mini" },
    );

    // The hook builds `profiles` from the running model alone when the stamped
    // profile vanished; that placeholder must stay non-selectable.
    expect(Object.keys(sources)).toEqual(["fast"]);
    expect(sources.fast.missing).toBe(true);
  });

  it("carries no credential material", () => {
    const sources = buildLlmProfileSources(
      [profile("fast", "openai/gpt-4o-mini")],
      [],
    );

    const serialized = JSON.stringify(sources);
    expect(serialized).not.toContain("api_key");
    expect(serialized).not.toContain("sk-");
  });
});
