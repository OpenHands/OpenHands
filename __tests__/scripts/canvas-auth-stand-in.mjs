/**
 * A stand-in for GitHub's and Google's OAuth servers, for the canvas-auth
 * tests and for live checks before real OAuth apps exist. It checks what the
 * real providers check (client secret, redirect URI, PKCE verifier, single-use
 * codes) and signs Google ID tokens with its own RSA key.
 *
 * Who signs in is chosen ahead of time: POST /__as {provider, user}. The
 * authorize step then answers at once with a redirect back to the callback.
 *
 * Run alone for a live check:
 *   node __tests__/scripts/canvas-auth-stand-in.mjs --port 18900
 * then start the host with OH_CANVAS_AUTH_GITHUB_BASE_URL and
 * OH_CANVAS_AUTH_GOOGLE_BASE_URL set to http://127.0.0.1:18900/github and
 * http://127.0.0.1:18900/google, and any client ID with secret "stand-in-secret".
 */

import {
  createHash,
  generateKeyPairSync,
  randomBytes,
  sign,
} from "node:crypto";
import { createServer } from "node:http";
import { pathToFileURL } from "node:url";

export const STAND_IN_CLIENT_SECRET = "stand-in-secret";

export function startProviderStandIn({ port = 0, host = "127.0.0.1" } = {}) {
  const { privateKey, publicKey } = generateKeyPairSync("rsa", {
    modulusLength: 2048,
  });
  const kid = "stand-in-1";
  const publicJwk = {
    ...publicKey.export({ format: "jwk" }),
    kid,
    alg: "RS256",
    use: "sig",
  };
  const codes = new Map();
  const tokens = new Map();
  const githubUsers = new Map();
  const signInAs = { github: null, google: null };
  let base = "";

  const json = (res, status, body) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(body));
  };
  const readBody = (req) =>
    new Promise((resolve) => {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => resolve(Buffer.concat(chunks).toString()));
    });
  const b64 = (v) => Buffer.from(JSON.stringify(v)).toString("base64url");

  function authorize(provider, url, res) {
    const user = signInAs[provider];
    const redirect = new URL(url.searchParams.get("redirect_uri"));
    if (!user) {
      redirect.searchParams.set("error", "access_denied");
    } else {
      const code = randomBytes(16).toString("hex");
      codes.set(code, {
        provider,
        user,
        clientId: url.searchParams.get("client_id"),
        redirectUri: url.searchParams.get("redirect_uri"),
        challenge: url.searchParams.get("code_challenge"),
        nonce: url.searchParams.get("nonce"),
      });
      redirect.searchParams.set("code", code);
    }
    redirect.searchParams.set("state", url.searchParams.get("state"));
    res.writeHead(302, { Location: redirect.href });
    res.end();
  }

  /** Spend a code if everything a real provider checks matches. */
  function redeem(provider, form) {
    const code = form.get("code");
    const grant = codes.get(code);
    codes.delete(code);
    if (!grant || grant.provider !== provider) return null;
    const verifierHash = createHash("sha256")
      .update(form.get("code_verifier") ?? "")
      .digest("base64url");
    if (
      form.get("client_id") !== grant.clientId ||
      form.get("client_secret") !== STAND_IN_CLIENT_SECRET ||
      form.get("redirect_uri") !== grant.redirectUri ||
      verifierHash !== grant.challenge
    ) {
      return null;
    }
    return grant;
  }

  const server = createServer(async (req, res) => {
    const url = new URL(req.url, "http://stand-in");
    const p = url.pathname;
    if (req.method === "POST" && p === "/__as") {
      const { provider, user } = JSON.parse(await readBody(req));
      signInAs[provider] = user;
      if (provider === "github" && user)
        githubUsers.set(user.login.toLowerCase(), user);
      json(res, 200, { ok: true });
      return;
    }
    if (req.method === "POST" && p === "/__github-user") {
      const user = JSON.parse(await readBody(req));
      githubUsers.set(user.login.toLowerCase(), user);
      json(res, 200, { ok: true });
      return;
    }
    // GitHub
    if (req.method === "GET" && p === "/github/login/oauth/authorize") {
      authorize("github", url, res);
      return;
    }
    if (req.method === "POST" && p === "/github/login/oauth/access_token") {
      const grant = redeem("github", new URLSearchParams(await readBody(req)));
      if (!grant) {
        json(res, 200, { error: "bad_verification_code" });
        return;
      }
      const token = `gho_${randomBytes(12).toString("hex")}`;
      tokens.set(token, grant.user);
      json(res, 200, { access_token: token, token_type: "bearer", scope: "" });
      return;
    }
    if (req.method === "GET" && p === "/github/api/user") {
      const user = tokens.get(
        String(req.headers.authorization).replace(/^Bearer /, ""),
      );
      if (!user) {
        json(res, 401, { message: "Bad credentials" });
        return;
      }
      json(res, 200, user);
      return;
    }
    const lookup = /^\/github\/api\/users\/([^/]+)$/.exec(p);
    if (req.method === "GET" && lookup) {
      const user = githubUsers.get(decodeURIComponent(lookup[1]).toLowerCase());
      if (!user) {
        json(res, 404, { message: "Not Found" });
        return;
      }
      json(res, 200, { ...user, html_url: `https://github.com/${user.login}` });
      return;
    }
    const byId = /^\/github\/api\/user\/(\d+)$/.exec(p);
    if (req.method === "GET" && byId) {
      const user = [...githubUsers.values()].find(
        (u) => String(u.id) === byId[1],
      );
      if (!user) {
        json(res, 404, { message: "Not Found" });
        return;
      }
      json(res, 200, { ...user, html_url: `https://github.com/${user.login}` });
      return;
    }
    // Google
    if (req.method === "GET" && p === "/google/o/oauth2/v2/auth") {
      authorize("google", url, res);
      return;
    }
    if (req.method === "POST" && p === "/google/token") {
      const grant = redeem("google", new URLSearchParams(await readBody(req)));
      if (!grant) {
        json(res, 400, { error: "invalid_grant" });
        return;
      }
      const t = Math.floor(Date.now() / 1000);
      const claims = {
        iss: `${base}/google`,
        aud: grant.clientId,
        azp: grant.clientId,
        sub: grant.user.sub,
        email: grant.user.email,
        email_verified: grant.user.email_verified ?? true,
        name: grant.user.name,
        picture: grant.user.picture,
        nonce: grant.nonce,
        iat: t,
        exp: t + 3600,
      };
      const input = `${b64({ alg: "RS256", kid, typ: "JWT" })}.${b64(claims)}`;
      const signature = sign("sha256", Buffer.from(input), privateKey).toString(
        "base64url",
      );
      json(res, 200, {
        access_token: "ya29.stand-in",
        id_token: `${input}.${signature}`,
      });
      return;
    }
    if (req.method === "GET" && p === "/google/oauth2/v3/certs") {
      json(res, 200, { keys: [publicJwk] });
      return;
    }
    json(res, 404, { error: "not_found" });
  });

  return new Promise((resolve) => {
    server.listen(port, host, () => {
      base = `http://${host}:${server.address().port}`;
      resolve({
        base,
        githubBase: `${base}/github`,
        googleBase: `${base}/google`,
        signInAs(provider, user) {
          signInAs[provider] = user;
          if (provider === "github" && user)
            githubUsers.set(user.login.toLowerCase(), user);
        },
        addGitHubUser: (user) =>
          githubUsers.set(user.login.toLowerCase(), user),
        close: () => new Promise((done) => server.close(done)),
      });
    });
  });
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const portFlag = process.argv.indexOf("--port");
  const port = portFlag > 0 ? Number(process.argv[portFlag + 1]) : 18900;
  startProviderStandIn({ port }).then((standIn) => {
    console.log(
      `Provider stand-in on ${standIn.base} (github: ${standIn.githubBase}, google: ${standIn.googleBase})`,
    );
  });
}
