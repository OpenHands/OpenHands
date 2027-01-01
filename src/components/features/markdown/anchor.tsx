import React from "react";
import { ExtraProps } from "react-markdown";
import { AUTHORED_ID_PREFIX } from "./rehype-heading-ids";

export function anchor({
  href,
  children,
}: React.ClassAttributes<HTMLAnchorElement> &
  React.AnchorHTMLAttributes<HTMLAnchorElement> &
  ExtraProps) {
  return (
    <a
      className="text-link underline"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
    >
      {children}
    </a>
  );
}

function scrollToFragment(event: React.MouseEvent<HTMLAnchorElement>) {
  if (
    event.defaultPrevented ||
    event.button !== 0 ||
    event.metaKey ||
    event.ctrlKey ||
    event.shiftKey ||
    event.altKey
  ) {
    return;
  }
  // Stay off the URL: a hash change would also reach the app's router.
  event.preventDefault();
  const raw = event.currentTarget.getAttribute("href")?.slice(1) ?? "";
  let fragment = raw;
  try {
    fragment = decodeURIComponent(raw);
  } catch {
    // A malformed escape is looked up as written.
  }
  event.currentTarget.ownerDocument
    .getElementById(`${AUTHORED_ID_PREFIX}${fragment}`)
    ?.scrollIntoView({ block: "start" });
}

/**
 * The link renderer for a document with a table of contents. A `#fragment`
 * link scrolls to its heading or anchor in the page, and an `<a id>` with no
 * `href` keeps its `id` as a target, rendered as a `span`. Every other link is the standard one.
 */
export function inPageAnchor(
  props: React.ClassAttributes<HTMLAnchorElement> &
    React.AnchorHTMLAttributes<HTMLAnchorElement> &
    ExtraProps,
) {
  const { href, id, children } = props;
  if (!href) return <span id={id}>{children}</span>;
  if (!href.startsWith("#")) return React.createElement(anchor, props);
  return (
    <a
      id={id}
      className="text-link underline"
      href={href}
      onClick={scrollToFragment}
    >
      {children}
    </a>
  );
}
