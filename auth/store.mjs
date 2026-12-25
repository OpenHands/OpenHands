/**
 * The member store: members, their sign-in identities, invites and
 * sessions, in one SQLite file under the Canvas state directory. An agent is
 * a member too (id `agent:<uuid>`), whose key is a session that never expires.
 *
 * No table names a conversation, project or any other resource, so nothing
 * here can become an owner: access is the member's role and nothing else.
 *
 * The SQL is plain (no SQLite-only features beyond `INSERT OR IGNORE`), so a
 * Cloudflare deployment can later run the same statements on D1.
 *
 * Secrets are never stored: a session, invite or agent key keeps only the SHA-256
 * of its random secret, and provider tokens never reach this file.
 */

import { createHash, randomBytes, randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";

export const ROLES = /** @type {const} */ (["read", "write"]);
export const PROVIDERS = /** @type {const} */ (["github", "google"]);
export const GUEST_ID = "guest";
/** This computer's own write member, signed in by a launcher's link. */
export const LOCAL_ID = "local";

const DAY_MS = 24 * 60 * 60 * 1000;
/** A member's browser session: renewed by use for 30 days, re-login after 90. */
export const SESSION_IDLE_MS = 30 * DAY_MS;
export const SESSION_ABSOLUTE_MS = 90 * DAY_MS;
/** A guest session lasts one day and is never renewed. */
export const GUEST_SESSION_MS = 1 * DAY_MS;
export const INVITE_TTL_MS = 7 * DAY_MS;
/** How long the launcher's one-time sign-in link stays good. */
export const LOCAL_LINK_MS = 15 * 60 * 1000;
/** How often a session in use writes its new expiry and last-seen time. */
const TOUCH_INTERVAL_MS = 60 * 1000;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS members (
  id TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  avatar_url TEXT,
  email TEXT,
  role TEXT NOT NULL CHECK (role IN ('read', 'write')),
  status TEXT NOT NULL CHECK (status IN ('active', 'disabled')),
  is_guest INTEGER NOT NULL DEFAULT 0,
  generation INTEGER NOT NULL DEFAULT 1,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS identities (
  provider TEXT NOT NULL CHECK (provider IN ('github', 'google')),
  subject TEXT NOT NULL,
  member_id TEXT NOT NULL REFERENCES members(id),
  display_login TEXT,
  linked_at INTEGER,
  PRIMARY KEY (provider, subject)
);
CREATE TABLE IF NOT EXISTS invites (
  id TEXT PRIMARY KEY,
  digest TEXT NOT NULL UNIQUE,
  role TEXT NOT NULL CHECK (role IN ('read', 'write')),
  for_provider TEXT NOT NULL CHECK (for_provider IN ('github', 'google')),
  for_subject TEXT NOT NULL,
  display TEXT,
  created_by TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  used_at INTEGER,
  used_by TEXT,
  revoked_at INTEGER
);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  secret_hash TEXT NOT NULL UNIQUE,
  member_id TEXT NOT NULL REFERENCES members(id),
  generation INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  last_seen INTEGER NOT NULL,
  expires_at INTEGER NOT NULL,
  absolute_expires_at INTEGER NOT NULL,
  sliding INTEGER NOT NULL,
  user_agent TEXT,
  ip TEXT,
  revoked_at INTEGER
);
CREATE INDEX IF NOT EXISTS sessions_member ON sessions(member_id);
`;

export class StoreError extends Error {
  /**
   * @param {string} code One of the API error codes (invalid, not_found, conflict, last_writer)
   * @param {string} message Shown to people
   */
  constructor(code, message) {
    super(message);
    this.code = code;
  }
}

export function sha256(value) {
  return createHash("sha256").update(value).digest("hex");
}

export function newSecret() {
  return randomBytes(32).toString("base64url");
}

/** Agent keys start with this, so a leaked one is easy to spot. */
export const KEY_PREFIX = "ohk_";
const AGENT_PREFIX = "agent:";
const AGENT_NAME_MAX = 80;
/** An agent's key lasts until its member is disabled or changes role. */
const NEVER = Number.MAX_SAFE_INTEGER;

export const isAgentId = (id) => String(id).startsWith(AGENT_PREFIX);

/**
 * @param {{ dir?: string, file?: string, now?: () => number }} options
 */
export function openMemberStore({ dir, file, now = Date.now }) {
  let location = file;
  if (!location) {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    location = path.join(dir, "members.sqlite");
  }
  const db = new DatabaseSync(location);
  db.exec("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;");
  db.exec(SCHEMA);

  const q = (sql) => db.prepare(sql);
  const transaction = (fn) => {
    db.exec("BEGIN IMMEDIATE");
    try {
      const result = fn();
      db.exec("COMMIT");
      return result;
    } catch (error) {
      db.exec("ROLLBACK");
      throw error;
    }
  };

  const getMemberRow = (id) => q("SELECT * FROM members WHERE id = ?").get(id);

  function identitiesOf(memberId) {
    return q(
      "SELECT provider, subject, display_login, linked_at FROM identities WHERE member_id = ? ORDER BY provider",
    ).all(memberId);
  }

  function isSignedIn(memberId, generation) {
    const t = now();
    return Boolean(
      q(
        `SELECT 1 FROM sessions WHERE member_id = ? AND generation = ?
         AND revoked_at IS NULL AND expires_at > ? LIMIT 1`,
      ).get(memberId, generation, t),
    );
  }

  function lastSeen(memberId) {
    const row = q(
      "SELECT MAX(last_seen) AS at FROM sessions WHERE member_id = ?",
    ).get(memberId);
    return row?.at ?? null;
  }

  function describe(row) {
    if (!row) return null;
    return {
      id: row.id,
      display_name: row.display_name,
      avatar_url: row.avatar_url ?? null,
      email: row.email ?? null,
      role: row.role,
      status: row.status,
      is_guest: Boolean(row.is_guest),
      is_agent: isAgentId(row.id),
      generation: row.generation,
      identities: identitiesOf(row.id),
      signed_in: isSignedIn(row.id, row.generation),
      last_seen: lastSeen(row.id),
    };
  }

  /** People with write: agents and Guest never keep an instance open. */
  function activeWriters() {
    return q(
      `SELECT COUNT(*) AS n FROM members WHERE role = 'write' AND status = 'active'
       AND is_guest = 0 AND id NOT LIKE '${AGENT_PREFIX}%'`,
    ).get().n;
  }

  return {
    location,
    close: () => db.close(),

    /** Bootstrap the configured writer once, preserving any existing membership. */
    addFirstMember(githubId) {
      return transaction(() => {
        if (
          q(
            "SELECT 1 FROM identities WHERE provider = 'github' AND subject = ?",
          ).get(githubId)
        ) {
          return null;
        }
        const id = randomUUID();
        const t = now();
        q(
          `INSERT INTO members (id, display_name, role, status, created_at, updated_at)
           VALUES (?, ?, 'write', 'active', ?, ?)`,
        ).run(id, `github:${githubId}`, t, t);
        q(
          "INSERT INTO identities (provider, subject, member_id) VALUES ('github', ?, ?)",
        ).run(githubId, id);
        return id;
      });
    },

    /**
     * Make sure the built-in Guest member exists. It starts disabled; a write
     * member turns it on and off on the Members page, like any member.
     */
    ensureGuest() {
      const t = now();
      q(
        `INSERT OR IGNORE INTO members (id, display_name, role, status, is_guest, created_at, updated_at)
         VALUES (?, 'Guest', 'read', 'disabled', 1, ?, ?)`,
      ).run(GUEST_ID, t, t);
    },

    findMemberByIdentity(provider, subject) {
      const row = q(
        `SELECT m.* FROM members m JOIN identities i ON i.member_id = m.id
         WHERE i.provider = ? AND i.subject = ?`,
      ).get(provider, subject);
      return describe(row);
    },

    /** Refresh what a provider says about a member on each sign-in. */
    recordSignIn(
      memberId,
      { provider, subject, login, name, avatarUrl, email },
    ) {
      const t = now();
      transaction(() => {
        q(
          `UPDATE identities SET display_login = ?, linked_at = COALESCE(linked_at, ?)
           WHERE provider = ? AND subject = ?`,
        ).run(login ?? null, t, provider, subject);
        q(
          `UPDATE members SET display_name = COALESCE(?, display_name),
           avatar_url = COALESCE(?, avatar_url), email = COALESCE(?, email), updated_at = ?
           WHERE id = ?`,
        ).run(
          name || login || null,
          avatarUrl ?? null,
          email ?? null,
          t,
          memberId,
        );
      });
      return describe(getMemberRow(memberId));
    },

    /** GitHub IDs of members who have never signed in, so we know no login. */
    githubIdsWithoutLogin: () =>
      q(
        "SELECT subject FROM identities WHERE provider = 'github' AND display_login IS NULL",
      )
        .all()
        .map((row) => row.subject),

    /**
     * Show a never-signed-in member as GitHub knows them, in place of the
     * "github:<id>" placeholder. Sign-in still refreshes these.
     */
    recordGithubProfile(subject, { login, name, avatarUrl }) {
      transaction(() => {
        const row = q(
          `UPDATE identities SET display_login = ?
           WHERE provider = 'github' AND subject = ? AND display_login IS NULL
           RETURNING member_id`,
        ).get(login, subject);
        if (!row) return;
        q(
          `UPDATE members SET avatar_url = COALESCE(avatar_url, ?), updated_at = ?,
           display_name = CASE WHEN display_name = ? THEN ? ELSE display_name END
           WHERE id = ?`,
        ).run(
          avatarUrl ?? null,
          now(),
          `github:${subject}`,
          name || login,
          row.member_id,
        );
      });
    },

    getMember: (id) => describe(getMemberRow(id)),

    /** Whether Guest is on: a status lookup only, for public requests. */
    guestOn: () =>
      q("SELECT 1 FROM members WHERE id = ? AND status = 'active'").get(
        GUEST_ID,
      ) !== undefined,

    listMembers() {
      const rows = q(
        `SELECT * FROM members ORDER BY is_guest, display_name COLLATE NOCASE`,
      ).all();
      return rows.map(describe);
    },

    /**
     * Change a member's role or status. Either change bumps the generation,
     * which ends every session minted before it. The last active write member
     * can be neither lowered nor disabled, so the instance cannot lock itself
     * out.
     */
    updateMember(id, { role, status }) {
      return transaction(() => {
        const row = getMemberRow(id);
        if (!row) throw new StoreError("not_found", "No such member.");
        if (role !== undefined && !ROLES.includes(role)) {
          throw new StoreError("invalid", "Role must be read or write.");
        }
        if (status !== undefined && !["active", "disabled"].includes(status)) {
          throw new StoreError("invalid", "Status must be active or disabled.");
        }
        if (row.is_guest && role !== undefined && role !== "read") {
          throw new StoreError("invalid", "Guest is always a read member.");
        }
        const nextRole = role ?? row.role;
        const nextStatus = status ?? row.status;
        if (nextRole === row.role && nextStatus === row.status) {
          return describe(row);
        }
        const losesWrite =
          !isAgentId(row.id) &&
          row.role === "write" &&
          row.status === "active" &&
          (nextRole !== "write" || nextStatus !== "active");
        if (losesWrite && activeWriters() <= 1) {
          throw new StoreError(
            "last_writer",
            "This is the last active write member. Give someone else write first.",
          );
        }
        q(
          `UPDATE members SET role = ?, status = ?, generation = generation + 1, updated_at = ?
           WHERE id = ?`,
        ).run(nextRole, nextStatus, now(), id);
        return describe(getMemberRow(id));
      });
    },

    createInvite({ role, forProvider, forSubject, display, createdBy }) {
      if (!ROLES.includes(role)) {
        throw new StoreError("invalid", "Role must be read or write.");
      }
      if (!PROVIDERS.includes(forProvider)) {
        throw new StoreError("invalid", "Provider must be github or google.");
      }
      let subject = String(forSubject ?? "").trim();
      if (forProvider === "github" && !/^\d{1,20}$/.test(subject)) {
        throw new StoreError(
          "invalid",
          "A GitHub invite names a numeric user ID.",
        );
      }
      if (forProvider === "google") {
        subject = subject.toLowerCase();
        if (
          subject.length > 254 ||
          !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(subject)
        ) {
          throw new StoreError(
            "invalid",
            "Enter a valid Google email address.",
          );
        }
      }
      return transaction(() => {
        const existing =
          forProvider === "github"
            ? q(
                "SELECT 1 FROM identities WHERE provider = 'github' AND subject = ?",
              ).get(subject)
            : q(
                "SELECT 1 FROM members WHERE is_guest = 0 AND LOWER(email) = ? AND id IN (SELECT member_id FROM identities WHERE provider = 'google')",
              ).get(subject);
        if (existing) {
          throw new StoreError("conflict", "That person is already a member.");
        }
        const secret = newSecret();
        const id = randomUUID();
        const t = now();
        q(
          `INSERT INTO invites (id, digest, role, for_provider, for_subject, display,
           created_by, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        ).run(
          id,
          sha256(secret),
          role,
          forProvider,
          subject,
          display ? JSON.stringify(display) : null,
          createdBy,
          t,
          t + INVITE_TTL_MS,
        );
        return { invite: this.getInvite(id), secret };
      });
    },

    getInvite(id) {
      const row = q("SELECT * FROM invites WHERE id = ?").get(id);
      if (!row) return null;
      return {
        id: row.id,
        role: row.role,
        for_provider: row.for_provider,
        for_subject: row.for_subject,
        display: row.display ? JSON.parse(row.display) : null,
        expires_at: row.expires_at,
        created_by: row.created_by,
        created_at: row.created_at,
        used_at: row.used_at ?? null,
      };
    },

    /** Invites still waiting: neither used, revoked nor expired. */
    listInvites() {
      return q(
        `SELECT id FROM invites WHERE used_at IS NULL AND revoked_at IS NULL AND expires_at > ?
         ORDER BY created_at DESC`,
      )
        .all(now())
        .map((row) => this.getInvite(row.id));
    },

    revokeInvite(id) {
      const result = q(
        "UPDATE invites SET revoked_at = ? WHERE id = ? AND used_at IS NULL AND revoked_at IS NULL",
      ).run(now(), id);
      if (result.changes === 0)
        throw new StoreError("not_found", "No such open invite.");
    },

    /** The open invite a secret names, without spending it. */
    peekInvite(secret) {
      if (typeof secret !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(secret))
        return null;
      const row = q(
        `SELECT id FROM invites WHERE digest = ? AND used_at IS NULL AND revoked_at IS NULL
         AND expires_at > ?`,
      ).get(sha256(secret), now());
      return row ? this.getInvite(row.id) : null;
    },

    /**
     * Spend an invite for the person it names and make them a member, in one
     * transaction. Returns null when the invite is gone or names someone else.
     * For a Google invite the verified email must match; the member is then
     * bound to Google's stable `sub`, never the email.
     */
    redeemInvite(secret, identity) {
      return transaction(() => {
        const invite = this.peekInvite(secret);
        if (!invite || invite.for_provider !== identity.provider) return null;
        const matches =
          identity.provider === "github"
            ? invite.for_subject === identity.subject
            : identity.emailVerified === true &&
              invite.for_subject === String(identity.email ?? "").toLowerCase();
        if (!matches) return null;
        if (
          q("SELECT 1 FROM identities WHERE provider = ? AND subject = ?").get(
            identity.provider,
            identity.subject,
          )
        ) {
          return null;
        }
        const id = randomUUID();
        const t = now();
        q(
          `INSERT INTO members (id, display_name, avatar_url, email, role, status, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, 'active', ?, ?)`,
        ).run(
          id,
          identity.name || identity.login || identity.email || "Member",
          identity.avatarUrl ?? null,
          identity.email ?? null,
          invite.role,
          t,
          t,
        );
        q(
          `INSERT INTO identities (provider, subject, member_id, display_login, linked_at)
           VALUES (?, ?, ?, ?, ?)`,
        ).run(
          identity.provider,
          identity.subject,
          id,
          identity.login ?? null,
          t,
        );
        q("UPDATE invites SET used_at = ?, used_by = ? WHERE id = ?").run(
          t,
          id,
          invite.id,
        );
        return { member: describe(getMemberRow(id)), invite };
      });
    },

    /**
     * Open a session for a member. Returns the secret for the cookie; only its
     * hash is kept.
     */
    createSession(
      memberId,
      { guest = false, userAgent = null, ip = null } = {},
    ) {
      const row = getMemberRow(memberId);
      if (row?.status !== "active") {
        throw new StoreError("forbidden", "This member cannot sign in.");
      }
      const secret = newSecret();
      const t = now();
      const absolute = t + (guest ? GUEST_SESSION_MS : SESSION_ABSOLUTE_MS);
      const expires = guest
        ? absolute
        : Math.min(t + SESSION_IDLE_MS, absolute);
      const id = randomUUID();
      q(
        `INSERT INTO sessions (id, secret_hash, member_id, generation, created_at, last_seen,
         expires_at, absolute_expires_at, sliding, user_agent, ip)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ).run(
        id,
        sha256(secret),
        memberId,
        row.generation,
        t,
        t,
        expires,
        absolute,
        guest ? 0 : 1,
        userAgent ? String(userAgent).slice(0, 256) : null,
        ip,
      );
      return { id, secret, expiresAt: expires };
    },

    /**
     * The session and member a cookie secret stands for, or null. A session
     * ends when it expires, is revoked, or its member is disabled or changes
     * role (generation). Use slides the expiry forward, up to the absolute
     * limit; `touch: false` only checks, for the host's own sweeps, which
     * are not use.
     */
    resolveSession(secret, { touch = true } = {}) {
      if (
        typeof secret !== "string" ||
        secret.length < 20 ||
        secret.length > 128
      ) {
        return null;
      }
      const session = q("SELECT * FROM sessions WHERE secret_hash = ?").get(
        sha256(secret),
      );
      const t = now();
      if (session?.revoked_at !== null || session.expires_at <= t) {
        return null;
      }
      // An unspent local sign-in link is not a session: only
      // redeemLocalLink may spend it.
      if (session.member_id === LOCAL_ID && !session.sliding) return null;
      const member = getMemberRow(session.member_id);
      if (
        member?.status !== "active" ||
        member.generation !== session.generation
      ) {
        return null;
      }
      let expiresAt = session.expires_at;
      if (touch && t - session.last_seen >= TOUCH_INTERVAL_MS) {
        if (session.sliding) {
          expiresAt = Math.min(
            t + SESSION_IDLE_MS,
            session.absolute_expires_at,
          );
        }
        q("UPDATE sessions SET last_seen = ?, expires_at = ? WHERE id = ?").run(
          t,
          expiresAt,
          session.id,
        );
      }
      return {
        session: { id: session.id, expiresAt },
        member: describe(member),
      };
    },

    revokeSession(id) {
      q(
        "UPDATE sessions SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
      ).run(now(), id);
    },

    revokeMemberSessions(memberId) {
      if (!getMemberRow(memberId))
        throw new StoreError("not_found", "No such member.");
      return q(
        "UPDATE sessions SET revoked_at = ? WHERE member_id = ? AND revoked_at IS NULL",
      ).run(now(), memberId).changes;
    },

    /**
     * People sign in, agents use keys: an agent is a member with no sign-in
     * identity, and its key is a session that does not expire. Disabling the
     * agent or changing its role ends the key (generation), like any session.
     * The key is shown once; only its hash is kept.
     */
    createAgent({ name, role }) {
      if (!ROLES.includes(role)) {
        throw new StoreError("invalid", "Role must be read or write.");
      }
      const label = String(name ?? "").trim();
      if (!label || label.length > AGENT_NAME_MAX) {
        throw new StoreError(
          "invalid",
          `Name the agent (up to ${AGENT_NAME_MAX} characters).`,
        );
      }
      return transaction(() => {
        const id = `${AGENT_PREFIX}${randomUUID()}`;
        const secret = `${KEY_PREFIX}${newSecret()}`;
        const t = now();
        q(
          `INSERT INTO members (id, display_name, role, status, created_at, updated_at)
           VALUES (?, ?, ?, 'active', ?, ?)`,
        ).run(id, label, role, t, t);
        q(
          `INSERT INTO sessions (id, secret_hash, member_id, generation, created_at, last_seen,
           expires_at, absolute_expires_at, sliding) VALUES (?, ?, ?, 1, ?, ?, ?, ?, 0)`,
        ).run(randomUUID(), sha256(secret), id, t, t, NEVER, NEVER);
        return { member: describe(getMemberRow(id)), secret };
      });
    },

    /**
     * A one-time sign-in link for this computer: a Canvas on loopback has no
     * provider before anyone sets one up, so its launcher prints this link
     * (as Jupyter prints its token). Makes the `local` write member once;
     * the link is an unspent session of it that `redeemLocalLink` swaps for
     * a browser session. It lasts 15 minutes, and a new link ends older ones.
     * Disabling the member ends its links too.
     */
    createLocalLink() {
      const t = now();
      q(
        `INSERT OR IGNORE INTO members (id, display_name, role, status, created_at, updated_at)
         VALUES (?, 'This computer', 'write', 'active', ?, ?)`,
      ).run(LOCAL_ID, t, t);
      // A new link ends every earlier one that was not used.
      q(
        `UPDATE sessions SET revoked_at = ? WHERE member_id = ? AND sliding = 0
         AND revoked_at IS NULL`,
      ).run(t, LOCAL_ID);
      const secret = newSecret();
      q(
        `INSERT INTO sessions (id, secret_hash, member_id, generation, created_at, last_seen,
         expires_at, absolute_expires_at, sliding)
         SELECT ?, ?, id, generation, ?, ?, ?, ?, 0 FROM members WHERE id = ?`,
      ).run(
        randomUUID(),
        sha256(secret),
        t,
        t,
        t + LOCAL_LINK_MS,
        t + LOCAL_LINK_MS,
        LOCAL_ID,
      );
      return secret;
    },

    /** Spend a local sign-in link for a browser session, or null. */
    redeemLocalLink(secret, options = {}) {
      if (typeof secret !== "string" || !secret) return null;
      return transaction(() => {
        const link = q(
          `SELECT s.id FROM sessions s JOIN members m ON m.id = s.member_id
           WHERE s.secret_hash = ? AND m.id = ? AND m.status = 'active'
           AND s.generation = m.generation AND s.sliding = 0
           AND s.revoked_at IS NULL AND s.expires_at > ?`,
        ).get(sha256(secret), LOCAL_ID, now());
        if (!link) return null;
        this.revokeSession(link.id);
        return this.createSession(LOCAL_ID, options);
      });
    },

    activeWriters,
  };
}
