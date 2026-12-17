import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  SAMPLE_METRIC_CARDS,
  SAMPLE_OUTCOME_KEYS,
} from "#/fixtures/factory-metric-cards/sample-cards";
import type { MetricCardDescriptor } from "#/types/factory-metrics";
import {
  mergeOutcomeKeys,
  type MemberOutcomeDeclaration,
} from "#/utils/factory-metrics/merge-outcome-keys";
import { validateDescriptor } from "#/utils/factory-metrics/validate-descriptor";

const SAMPLE = path.resolve(
  __dirname,
  "../../.pr/factory-metric-cards/sample-factory",
);

const readManifest = (repoPath: string) =>
  JSON.parse(
    readFileSync(path.join(SAMPLE, repoPath, ".plugin/plugin.json"), "utf8"),
  );

function sampleFactory() {
  const factory = readManifest(".").factory;
  const members: MemberOutcomeDeclaration[] = factory.automations.map(
    (member: { id: string; plugin: { repo_path: string } }) => {
      const { outcomes } = readManifest(member.plugin.repo_path).automation;
      return {
        member_id: member.id,
        stream_name: outcomes.stream_name,
        keys: outcomes.keys,
      };
    },
  );
  return {
    members,
    cards: factory.metrics.cards as MetricCardDescriptor[],
  };
}

describe("sample factory manifest", () => {
  it("merges member keys into the registry the service checked", () => {
    const merged = mergeOutcomeKeys(sampleFactory().members);
    expect(merged.conflicts).toEqual([]);
    expect(merged.keys).toEqual(
      Object.fromEntries(
        Object.entries(SAMPLE_OUTCOME_KEYS).map(([key, definition]) => [
          key,
          {
            grain: null,
            shape: null,
            ...definition,
          },
        ]),
      ),
    );
    expect(merged.streams).toEqual({
      "code-review": [
        "prs_merged",
        "review_cost_usd",
        "review_passed",
        "open_prs",
        "queue_depth",
        "open_prs_table",
      ],
      "issue-to-pr": ["open_prs", "merged_daily"],
    });
  });

  it("declares cards that preflight accepts against the merged keys", () => {
    const { members, cards } = sampleFactory();
    const { keys, streams } = mergeOutcomeKeys(members);
    expect(
      cards.flatMap((card) => validateDescriptor(card, keys, streams)),
    ).toEqual([]);
  });

  it("carries the same cards as the UI fixture, minus the refused one", () => {
    expect(sampleFactory().cards).toEqual(
      SAMPLE_METRIC_CARDS.filter((card) => card.id !== "open-prs-sum"),
    );
  });
});

describe("mergeOutcomeKeys", () => {
  it("refuses one key with two meanings, naming both members", () => {
    const merged = mergeOutcomeKeys([
      {
        member_id: "review",
        stream_name: "code-review",
        keys: { items_completed: { type: "number" } },
      },
      {
        member_id: "triage",
        stream_name: "triage",
        keys: {
          items_completed: {
            type: "number",
            kind: "level",
            reporting: "periods",
            grain: "day",
          },
        },
      },
    ]);
    expect(merged.keys).toEqual({});
    expect(merged.conflicts.map((c) => c.key)).toEqual(["items_completed"]);
    expect(merged.conflicts[0].declared_by.map((d) => d.member_id)).toEqual([
      "review",
      "triage",
    ]);
  });

  it("treats an omitted kind and reporting as the contract 1 defaults", () => {
    const merged = mergeOutcomeKeys([
      { member_id: "a", keys: { done: { type: "number" } } },
      {
        member_id: "b",
        keys: { done: { type: "number", kind: "flow", reporting: "events" } },
      },
    ]);
    expect(merged.conflicts).toEqual([]);
    expect(merged.streams).toEqual({});
  });
});

describe("validateDescriptor with streams", () => {
  const { members } = sampleFactory();
  const { keys, streams } = mergeOutcomeKeys(members);
  const card = (streamName: string, key = "merged_daily") =>
    ({
      ...SAMPLE_METRIC_CARDS.find((c) => c.id === "merged-last-7-days")!,
      query: {
        ...SAMPLE_METRIC_CARDS.find((c) => c.id === "merged-last-7-days")!
          .query,
        source: { type: "outcomes", key, stream_name: streamName },
      },
    }) as MetricCardDescriptor;

  it("refuses a stream no member declares", () => {
    expect(
      validateDescriptor(card("docs"), keys, streams).map((p) => p.code),
    ).toEqual(["unknown_stream"]);
  });

  it("refuses a key the stream does not declare", () => {
    expect(
      validateDescriptor(card("code-review"), keys, streams).map((p) => p.code),
    ).toEqual(["key_not_in_stream"]);
  });
});
