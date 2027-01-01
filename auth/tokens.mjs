/**
 * Access tokens: short-lived ES384 JWTs the agent-server already verifies
 * (`auth_public_keys`, software-agent-sdk #7381). The private key stays on
 * the host; backends get the public key only.
 *
 * Where the key comes from, in order: `OH_CANVAS_AUTH_SIGNING_KEY` (a private
 * JWK, for deployments that configure both sides from one place), else the
 * host secret store (keychain or the file encrypted with `OH_SECRET_KEY`),
 * where a new key is saved the first time. With only an in-memory store the
 * key changes on every restart, and the host says so.
 */

import {
  createHash,
  createPrivateKey,
  createPublicKey,
  generateKeyPairSync,
  randomUUID,
  sign,
  verify,
} from "node:crypto";

export const ACCESS_TOKEN_TTL_SECONDS = 15 * 60;
export const SCOPE_WRITE = "api";
export const SCOPE_READ = "api:read";
export const SIGNING_KEY_ACCOUNT = "canvas-auth-signing-key";

const b64url = (value) => Buffer.from(value).toString("base64url");

/** RFC 7638 thumbprint of an EC public JWK, shortened: the key's `kid`. */
function thumbprint(jwk) {
  const canonical = JSON.stringify({
    crv: jwk.crv,
    kty: jwk.kty,
    x: jwk.x,
    y: jwk.y,
  });
  return createHash("sha256")
    .update(canonical)
    .digest("base64url")
    .slice(0, 16);
}

function loadPrivateJwk(text) {
  const jwk = JSON.parse(text);
  if (jwk?.kty !== "EC" || jwk.crv !== "P-384" || typeof jwk.d !== "string") {
    throw new Error("The signing key must be a private EC P-384 JWK.");
  }
  return createPrivateKey({ key: jwk, format: "jwk" });
}

/**
 * @param {{ env: Record<string, string | undefined>, secretStore: { read: Function, write: Function, isPersistent: boolean, label?: string }, log: (m: string) => void }} options
 */
export function loadSigningKey({ env, secretStore, log }) {
  let privateKey;
  const configured = env.OH_CANVAS_AUTH_SIGNING_KEY?.trim();
  if (configured) {
    privateKey = loadPrivateJwk(configured);
  } else {
    // Fixed messages: the store's own error text (a keyring tool's stderr)
    // is not ours to log. Startup still stops, since there is no signer.
    let stored;
    try {
      stored = secretStore.read(SIGNING_KEY_ACCOUNT);
    } catch {
      throw new Error(
        `could not read the token signing key (${SIGNING_KEY_ACCOUNT}) from ${secretStore.label ?? "the secret store"}; is the keyring unlocked for this user?`,
      );
    }
    if (stored) {
      privateKey = loadPrivateJwk(stored);
    } else {
      ({ privateKey } = generateKeyPairSync("ec", { namedCurve: "P-384" }));
      try {
        secretStore.write(
          SIGNING_KEY_ACCOUNT,
          JSON.stringify(privateKey.export({ format: "jwk" })),
        );
      } catch {
        throw new Error(
          `could not save a new token signing key (${SIGNING_KEY_ACCOUNT}) to ${secretStore.label ?? "the secret store"}; is the keyring unlocked for this user?`,
        );
      }
      if (!secretStore.isPersistent) {
        log(
          "the token signing key is kept in memory only, so it changes on restart; set OH_SECRET_KEY or OH_CANVAS_AUTH_SIGNING_KEY to keep it.",
        );
      }
    }
  }
  const publicJwk = createPublicKey(privateKey).export({ format: "jwk" });
  const kid = thumbprint(publicJwk);
  return {
    kid,
    privateKey,
    publicKey: createPublicKey(privateKey),
    publicJwk: { ...publicJwk, kid, alg: "ES384", use: "sig" },
  };
}

/**
 * @param {{ key: ReturnType<typeof loadSigningKey>, issuer: string, now?: () => number }} options
 */
export function createTokenIssuer({ key, issuer, now = Date.now }) {
  return {
    /**
     * Mint an access token for a member (or the legacy key) at one backend.
     *
     * @param {{ subject: string, name: string, role: "read" | "write", audience: string }} claims
     */
    mint({ subject, name, role, audience }) {
      const iat = Math.floor(now() / 1000);
      const header = { alg: "ES384", typ: "JWT", kid: key.kid };
      const payload = {
        iss: issuer,
        aud: audience,
        sub: subject,
        name,
        scope: role === "write" ? SCOPE_WRITE : SCOPE_READ,
        iat,
        nbf: iat,
        exp: iat + ACCESS_TOKEN_TTL_SECONDS,
        jti: randomUUID(),
      };
      const input = `${b64url(JSON.stringify(header))}.${b64url(JSON.stringify(payload))}`;
      const signature = sign("sha384", Buffer.from(input), {
        key: key.privateKey,
        dsaEncoding: "ieee-p1363",
      });
      return {
        token: `${input}.${signature.toString("base64url")}`,
        expiresAt: payload.exp * 1000,
      };
    },

    /**
     * Check a token this host signed for `audience`; returns its claims or
     * null. Used by host gates that accept tokens.
     */
    verify(token, audience) {
      if (typeof token !== "string") return null;
      const parts = token.split(".");
      if (parts.length !== 3) return null;
      try {
        const header = JSON.parse(
          Buffer.from(parts[0], "base64url").toString(),
        );
        if (header.alg !== "ES384" || header.kid !== key.kid) return null;
        const ok = verify(
          "sha384",
          Buffer.from(`${parts[0]}.${parts[1]}`),
          { key: key.publicKey, dsaEncoding: "ieee-p1363" },
          Buffer.from(parts[2], "base64url"),
        );
        if (!ok) return null;
        const claims = JSON.parse(
          Buffer.from(parts[1], "base64url").toString(),
        );
        const t = Math.floor(now() / 1000);
        if (
          claims.iss !== issuer ||
          claims.aud !== audience ||
          typeof claims.exp !== "number" ||
          typeof claims.nbf !== "number" ||
          claims.exp <= t ||
          claims.nbf > t + 30 ||
          claims.exp - claims.nbf > ACCESS_TOKEN_TTL_SECONDS ||
          ![SCOPE_WRITE, SCOPE_READ].includes(claims.scope)
        ) {
          return null;
        }
        return claims;
      } catch {
        return null;
      }
    },

    jwks: () => ({ keys: [key.publicJwk] }),
  };
}
