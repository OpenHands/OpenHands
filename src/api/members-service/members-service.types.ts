/** Wire shapes of the Canvas host's `/auth/*` member routes. */

export type MemberRole = "read" | "write";

export type MemberStatus = "active" | "disabled";

export type IdentityProvider = "github" | "google";

export interface CurrentMember {
  id: string;
  display_name: string;
  avatar_url: string | null;
  role: MemberRole;
  is_guest: boolean;
  /** An agent (people sign in, agents use keys): it manages nothing here. */
  is_agent?: boolean;
}

/** A new agent member and its key, shown once (the host keeps a digest). */
export interface CreatedAgent {
  member: Member;
  secret: string;
}

export interface MemberSession {
  /** The host has member sign-in (the auth module is on). */
  signInAvailable: boolean;
  /** Who is signed in on this browser; null when nobody is. */
  member: CurrentMember | null;
}

export interface MemberIdentity {
  provider: IdentityProvider;
  /** GitHub numeric ID or Google sub. */
  subject?: string;
  display_login: string;
  profile_url: string | null;
}

/**
 * One member as `GET /auth/members` lists it. Read callers get only the
 * first five fields, and only active members: who is in and with which
 * access. The rest (status, sign-in state, logins, email) is for write
 * members, who manage the list.
 */
export interface Member {
  id: string;
  display_name: string;
  avatar_url: string | null;
  role: MemberRole;
  is_guest: boolean;
  is_agent?: boolean;
  status?: MemberStatus;
  identities?: MemberIdentity[];
  /** Has an unexpired session on some device. */
  signed_in?: boolean;
  /** ISO time, or null for a member who never signed in. */
  last_seen?: string | null;
  email?: string | null;
}

export interface MemberUpdate {
  role?: MemberRole;
  status?: MemberStatus;
}

export interface GitHubUser {
  /** GitHub's numeric user ID: what an invite stores, since logins change hands. */
  id: number;
  login: string;
  name: string | null;
  avatar_url: string | null;
  html_url: string;
}

export interface InviteDisplay {
  login?: string;
  name?: string | null;
  avatar_url?: string | null;
}

export interface Invite {
  id: string;
  role: MemberRole;
  for_provider: IdentityProvider;
  /** GitHub numeric ID, or a Google email. */
  for_subject: string;
  display: InviteDisplay | null;
  expires_at: string;
  created_by: string | null;
  used_at: string | null;
}

export type CreateInviteRequest =
  | {
      role: MemberRole;
      for_provider: "github";
      for_subject: string;
      display: InviteDisplay;
    }
  | { role: MemberRole; for_provider: "google"; for_subject: string };

export interface CreatedInvite {
  invite: Invite;
  /** `<origin>/auth/sign-in#invite=<secret>`; returned only here. */
  url: string;
}
