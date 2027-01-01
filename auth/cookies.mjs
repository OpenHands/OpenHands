/**
 * The member session cookie on requests the host reads or forwards.
 */

export function readCookie(req, name) {
  const header = req.headers?.cookie;
  if (typeof header !== "string") return null;
  let found = null;
  for (const part of header.split(";")) {
    const eq = part.indexOf("=");
    if (eq < 0 || part.slice(0, eq).trim() !== name) continue;
    // Two cookies of the same name (one planted by a sibling subdomain): trust neither.
    if (found !== null) return null;
    found = part.slice(eq + 1).trim();
  }
  return found;
}

/** The Cookie header without `name`, so a backend never sees that cookie. */
export function withoutCookie(header, name) {
  if (typeof header !== "string") return header;
  const kept = header
    .split(";")
    .filter((part) => {
      const eq = part.indexOf("=");
      return eq < 0 || part.slice(0, eq).trim() !== name;
    })
    .map((part) => part.trim())
    .filter(Boolean);
  return kept.length > 0 ? kept.join("; ") : undefined;
}
