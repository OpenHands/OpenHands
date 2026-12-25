/**
 * The host's own sign-in page. It is plain HTML served by the auth module, so
 * signing in works before (and without) the Canvas app loading, and the
 * module stays in one directory. Its script is a separate file so the page
 * can carry a strict Content-Security-Policy with no inline script.
 */

import { readFileSync } from "node:fs";
import translations from "./page-translations.json" with { type: "json" };

// These pages are also served by the standalone host, before Canvas loads.
export function pageLanguage(acceptLanguage = "") {
  const preferred = acceptLanguage.split(",").map((entry) => {
    const [tag, weight = "q=1"] = entry.trim().split(/\s*;\s*/);
    const quality = /^q=(0(?:\.\d{0,3})?|1(?:\.0{0,3})?)$/i.exec(weight);
    return { tag, quality: quality ? Number(quality[1]) : 0 };
  });
  for (const { tag, quality } of preferred.sort(
    (a, b) => b.quality - a.quality,
  )) {
    if (!quality) continue;
    if (tag === "*") return "en";
    try {
      const locale = new Intl.Locale(tag);
      if (locale.language === "zh") {
        return locale.maximize().script === "Hant" ? "zh-TW" : "zh-CN";
      }
      if (locale.language === "ko") return "ko-KR";
      if (locale.language === "nb" || locale.language === "nn") return "no";
      if (Object.hasOwn(translations, locale.language)) return locale.language;
    } catch {
      // Ignore malformed language ranges and try the next preference.
    }
  }
  return "en";
}

export function pageCopy(language) {
  return translations[language];
}

export const PAGE_CSP =
  "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; " +
  "img-src 'self' https: data:; connect-src 'self'; form-action 'none'; " +
  "frame-ancestors 'none'; base-uri 'none'";

const STYLE = `
  body { font-family: ui-sans-serif, system-ui, sans-serif; background: #0b0e14;
         color: #e6e6e6; display: grid; place-items: center; min-height: 100vh; margin: 0; }
  .card { text-align: center; max-width: 26rem; padding: 2rem; }
  h1 { font-size: 1.1rem; font-weight: 600; }
  p { color: #9aa0aa; font-size: .9rem; line-height: 1.5; }
  button, a.button { display: block; width: 100%; box-sizing: border-box; margin: .6rem 0;
    padding: .7rem 1rem; border-radius: .5rem; border: 1px solid #2c313c; background: #161a22;
    color: #e6e6e6; font: inherit; cursor: pointer; text-decoration: none; }
  button:hover, a.button:hover { background: #1f2430; }
  button[disabled] { opacity: .5; cursor: default; }
  .error { color: #f08c8c; }
  .note { font-size: .8rem; }
  [hidden] { display: none !important; }`;

const OPENHANDS_MARK = readFileSync(
  new URL("./openhands-mark.svg", import.meta.url),
  "utf8",
).trim();

const SIGN_IN_STYLE = `
  html { color-scheme: light dark; }
  .brand { display: block; width: 3.75rem; height: auto; margin: 0 auto 1.15rem; }
  .brand [fill="white"] { fill: currentColor; }
  .card > h1 { font-size: 1.4rem; margin: 0; }
  .intro { margin: .55rem 0 1.4rem; }
  @media (prefers-color-scheme: light) {
    body { background: #f7f8fa; color: #171b24; }
    p { color: #525a67; }
    button, a.button { background: #fff; border-color: #b5bdcb; color: #171b24; }
    button:hover, a.button:hover { background: #edf0f5; }
    .error { color: #a12828; }
  }`;

export const escapeHtml = (text) =>
  String(text).replace(
    /[&<>"']/g,
    (character) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[character],
  );

/**
 * @param {{ providers: { id: string, label: string }[], guest: boolean, language?: string, message?: string | null }} options
 */
export function renderSignInPage({
  providers,
  guest,
  language = "en",
  message = null,
}) {
  const copy = pageCopy(language);
  const buttons = providers
    .map(
      (p) =>
        `<button type="button" data-provider="${escapeHtml(p.id)}">${escapeHtml(copy.provider.replace("{provider}", () => p.label))}</button>`,
    )
    .join("\n");
  const guestBlock = guest
    ? `<div data-guest>
<button type="button" data-guest-button>${copy.guest}</button>
<p class="note">${copy.guestNote}</p>
</div>`
    : "";
  const none =
    providers.length === 0 && !guest ? `<p>${copy.noMethod}</p>` : "";
  return `<!doctype html>
<html lang="${language}" dir="${language === "ar" ? "rtl" : "ltr"}">
<head><meta charset="utf-8"><title>${copy.title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<style>${STYLE}${SIGN_IN_STYLE}</style>
</head>
<body><main class="card">
${OPENHANDS_MARK}
<h1>${copy.title}</h1>
<p class="intro">${escapeHtml(copy.intro)}</p>
<p id="invite" data-read="${escapeHtml(copy.inviteRead)}" data-write="${escapeHtml(copy.inviteWrite)}" hidden></p>
<p id="error" data-fallback="${escapeHtml(copy.failed)}" class="error"${message ? "" : " hidden"}>${message ? escapeHtml(message) : ""}</p>
${buttons}
${guestBlock}
${none}
</main>
<script src="/auth/sign-in.js"></script>
</body>
</html>`;
}

/** The sign-in page's script. The invite secret travels in the fragment. */
export const SIGN_IN_SCRIPT = String.raw`(function () {
  "use strict";
  var fragment = new URLSearchParams(location.hash.slice(1));
  var invite = fragment.get("invite");
  // Take the secret out of the address bar and history at once.
  if (location.hash) history.replaceState(null, "", location.pathname + location.search);
  var returnTo = new URLSearchParams(location.search).get("return_to") || "/";
  // Only a path on this host; the server applies the same rule to what it returns.
  if (!/^\/(?![\/\\])/.test(returnTo) || /[\u0000-\u001f\\]/.test(returnTo)) returnTo = "/";
  var errorBox = document.getElementById("error");
  var buttons = Array.prototype.slice.call(document.querySelectorAll("button"));

  function post(path, body) {
    return fetch(path, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-OH-Auth": "1" },
      body: JSON.stringify(body || {}),
    }).catch(function () { throw new Error(errorBox.dataset.fallback); }).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) {
          throw new Error((response.status < 500 && data && data.error && data.error.message) || errorBox.dataset.fallback);
        }
        return data;
      });
    });
  }
  function fail(error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
    buttons.forEach(function (b) { b.disabled = false; });
  }

  // Already signed in and no invite to redeem: nothing to do here.
  if (!invite) {
    fetch("/auth/me", { credentials: "same-origin" }).then(function (response) {
      if (response.ok) location.replace(returnTo);
    });
  }

  if (invite) {
    post("/auth/invites/peek", { invite: invite }).then(function (data) {
      var who = data.display && (data.display.login || data.display.name) || data.for_subject;
      var box = document.getElementById("invite");
      var template = data.role === "write" ? box.dataset.write : box.dataset.read;
      var provider = data.for_provider === "github" ? "GitHub" : "Google";
      box.textContent = template.replace("{account}", function () {
        return who ? provider + " " + who : provider;
      });
      box.hidden = false;
      buttons.forEach(function (b) {
        if (b.dataset.provider && b.dataset.provider !== data.for_provider) b.hidden = true;
      });
      var guestBlock = document.querySelector("[data-guest]");
      if (guestBlock) guestBlock.hidden = true;
    }, fail);
  }

  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      buttons.forEach(function (b) { b.disabled = true; });
      if (button.hasAttribute("data-guest-button")) {
        post("/auth/guest", { return_to: returnTo }).then(function (data) {
          location.assign(data.return_to);
        }, fail);
        return;
      }
      post("/auth/" + button.dataset.provider + "/begin", { invite: invite, return_to: returnTo })
        .then(function (data) { location.assign(data.authorize_url); }, fail);
    });
  });
}());
`;

/** What a browser sees when a provider's return cannot finish a sign-in. */
export function renderCallbackError({ message, signInPath, language = "en" }) {
  const copy = pageCopy(language);
  return `<!doctype html>
<html lang="${language}" dir="${language === "ar" ? "rtl" : "ltr"}">
<head><meta charset="utf-8"><title>${copy.callbackTitle}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<style>${STYLE}</style>
</head>
<body><main class="card">
<h1>${copy.callbackTitle}</h1>
<p>${escapeHtml(message)}</p>
<a class="button" href="${escapeHtml(signInPath)}">${copy.back}</a>
</main></body>
</html>`;
}
