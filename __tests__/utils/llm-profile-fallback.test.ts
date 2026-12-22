import { describe, expect, it } from "vitest";
import type { SettingsSchema } from "#/types/settings";
import {
  applyFallbackProfileNames,
  dedupeProfileNames,
  getFallbackProfileMode,
  getFallbackProfileNames,
  sameProfileNameList,
  schemaSupportsFallbackStrategy,
} from "#/utils/llm-profile-fallback";

const schemaWithFallback: SettingsSchema = {
  model_name: "AgentSettings",
  sections: [
    {
      key: "llm",
      label: "LLM",
      fields: [
        {
          key: "llm.fallback_strategy",
          label: "Fallback LLM profiles",
          section: "llm",
          section_label: "LLM",
          value_type: "object",
          default: null,
          choices: [],
          depends_on: [],
          prominence: "major",
          secret: false,
          required: false,
        },
      ],
    },
  ],
};

const schemaWithoutFallback: SettingsSchema = {
  ...schemaWithFallback,
  sections: [
    {
      ...schemaWithFallback.sections[0],
      fields: [
        {
          ...schemaWithFallback.sections[0].fields[0],
          key: "llm.temperature",
          label: "Temperature",
          value_type: "number",
        },
      ],
    },
  ],
};

describe("llm-profile-fallback", () => {
  it("reads the ordered chain from a profile config", () => {
    expect(
      getFallbackProfileNames({
        model: "openai/deepseek/deepseek-v4.1-flash",
        fallback_strategy: {
          fallback_llms: ["omp-deepseek", "omp-sol", "omp-deepseek", 7, ""],
          profile_store_dir: "/profiles",
        },
      }),
    ).toEqual(["omp-deepseek", "omp-sol"]);
  });

  it("returns an empty list for missing or malformed strategy shapes", () => {
    expect(getFallbackProfileNames(undefined)).toEqual([]);
    expect(getFallbackProfileNames({})).toEqual([]);
    expect(getFallbackProfileNames({ fallback_strategy: "invalid" })).toEqual(
      [],
    );
    expect(
      getFallbackProfileNames({ fallback_strategy: { fallback_llms: "nope" } }),
    ).toEqual([]);
  });

  it("writes the chain while preserving unrelated config and strategy keys", () => {
    const config = {
      model: "openai/deepseek/deepseek-v4.1-flash",
      temperature: 0.2,
      fallback_strategy: { profile_store_dir: "/legacy/store" },
    };

    const updated = applyFallbackProfileNames(config, [
      "omp-deepseek",
      "omp-deepseek",
      "omp-sol",
    ]);

    expect(updated).toEqual({
      model: "openai/deepseek/deepseek-v4.1-flash",
      temperature: 0.2,
      fallback_strategy: {
        profile_store_dir: "/legacy/store",
        fallback_llms: ["omp-deepseek", "omp-sol"],
      },
    });
    expect(getFallbackProfileNames(updated)).toEqual([
      "omp-deepseek",
      "omp-sol",
    ]);
  });

  it("reads and writes the sticky-session fallback mode", () => {
    expect(
      getFallbackProfileMode({
        fallback_strategy: {
          fallback_llms: ["backup"],
          mode: "sticky_session",
        },
      }),
    ).toBe("sticky_session");
    expect(getFallbackProfileMode({ fallback_strategy: "invalid" })).toBe(
      "retry_primary",
    );

    const sticky = applyFallbackProfileNames(
      {
        model: "openai/gpt-4o",
        fallback_strategy: { fallback_llms: ["backup"] },
      },
      ["backup"],
      "sticky_session",
    );
    expect(sticky.fallback_strategy).toEqual({
      fallback_llms: ["backup"],
      mode: "sticky_session",
    });
    expect(getFallbackProfileMode(sticky)).toBe("sticky_session");

    const retry = applyFallbackProfileNames(
      sticky,
      ["backup"],
      "retry_primary",
    );
    expect(retry.fallback_strategy).toEqual({ fallback_llms: ["backup"] });
  });

  it("removes fallback_strategy when the chain is cleared", () => {
    const updated = applyFallbackProfileNames(
      {
        model: "openai/gpt-4o",
        fallback_strategy: { fallback_llms: ["backup"] },
      },
      [],
    );

    expect(updated).toEqual({ model: "openai/gpt-4o" });
    expect(updated).not.toHaveProperty("fallback_strategy");
  });

  it("compares ordered profile lists", () => {
    expect(sameProfileNameList(["a", "b"], ["a", "b"])).toBe(true);
    expect(sameProfileNameList(["a", "b"], ["b", "a"])).toBe(false);
    expect(dedupeProfileNames(["a", "a", "", "b"])).toEqual(["a", "b"]);
  });

  it("detects fallback support from the SDK settings schema", () => {
    expect(schemaSupportsFallbackStrategy(schemaWithFallback)).toBe(true);
    expect(schemaSupportsFallbackStrategy(schemaWithoutFallback)).toBe(false);
    expect(schemaSupportsFallbackStrategy(null)).toBe(false);
  });
});
