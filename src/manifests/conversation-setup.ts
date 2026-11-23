import { SETUP_VERSION } from "./types";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Give a catalog entry that ships no setup block the assisted one it implies.
 *
 * Such an entry is set up by handing its skill's slash command to an agent, so
 * every template can open the same setup page: an assisted block has no form
 * to answer and seeds the conversation the card used to start directly. The
 * result is still a candidate, admitted by the same validation as a published
 * block. The message is an instruction to the agent, not UI copy, so it is
 * English like the launch prompt it extends.
 */
export function withConversationSetup(candidate: unknown): unknown {
  if (!isRecord(candidate) || candidate.setup !== undefined) return candidate;
  if (typeof candidate.name !== "string") return candidate;
  return {
    ...candidate,
    setup: {
      version: SETUP_VERSION,
      mode: "assisted",
      form: { args: {} },
      message: `Help me set up the ${candidate.name} automation.`,
    },
  };
}
