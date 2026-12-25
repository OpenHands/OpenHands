/**
 * Append-only write log: one JSON line per change a member (or the legacy
 * key) makes through the host, with who and when. Never bodies, messages or
 * secrets. It is for attribution and audit only: nothing reads it to decide
 * access.
 *
 * The agent-server keeps its own log of writes to its routes (design: "Write
 * log"); this one covers what passes through the host: sign-ins, member,
 * agent and invite changes.
 */

import { appendFileSync, mkdirSync } from "node:fs";
import path from "node:path";

/**
 * @param {{ dir: string | null, now?: () => number, log?: (m: string) => void }} options
 */
export function openWriteLog({ dir, now = Date.now, log = () => {} }) {
  const file = dir ? path.join(dir, "audit.jsonl") : null;
  if (dir) mkdirSync(dir, { recursive: true, mode: 0o700 });
  let warned = false;
  return {
    file,
    /**
     * @param {{ id: string, name: string, role: string } | null} actor
     * @param {string} action e.g. "member.update", "agent.create"
     * @param {Record<string, unknown>} [details] target ids, route, status
     */
    record(actor, action, details = {}) {
      const line = JSON.stringify({
        at: new Date(now()).toISOString(),
        actor: actor
          ? { id: actor.id, name: actor.name, role: actor.role }
          : null,
        action,
        ...details,
      });
      if (!file) return;
      try {
        appendFileSync(file, `${line}\n`, { mode: 0o600, flag: "a" });
      } catch (error) {
        if (!warned) {
          warned = true;
          log(`cannot write ${file}: ${error.message}`);
        }
      }
    },
  };
}
