import { describe, expect, it } from "vitest";
import { buildProfileLlmConfig } from "#/components/features/settings/llm-profiles/llm-profile-form";

const options = (overrides: {
  baseConfig?: Record<string, unknown>;
  dirtyLlm?: Record<string, unknown>;
}) => ({
  baseConfig: { model: "openai/gpt-4o", api_key: "enc", ...overrides.baseConfig },
  dirtyLlm: overrides.dirtyLlm ?? {},
  values: {},
  view: "all" as const,
  supportsConnections: false,
  isCloud: false,
});

describe("buildProfileLlmConfig stream", () => {
  it("saves stream: false when the form reports the Stream switch off", () => {
    // Arrange + Act
    const { llmConfig } = buildProfileLlmConfig(
      options({ baseConfig: { stream: true }, dirtyLlm: { stream: false } }),
    );

    // Assert — the saved profile must match what Edit > All shows afterwards.
    expect(llmConfig.stream).toBe(false);
  });

  it("keeps stream: false on a save that never touched the switch", () => {
    // Arrange: a profile created through the API with streaming off.
    // Act
    const { llmConfig } = buildProfileLlmConfig(
      options({ baseConfig: { stream: false } }),
    );

    // Assert — an untouched field is preserved, not overwritten.
    expect(llmConfig.stream).toBe(false);
  });

  it("defaults a new profile to streaming when nothing sets stream", () => {
    // Act
    const { llmConfig } = buildProfileLlmConfig(options({}));

    // Assert
    expect(llmConfig.stream).toBe(true);
  });
});
