import { ArrowUpRight, ChevronRight } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";

export interface CardLink {
  kind: "internal" | "external";
  url: string;
}

/**
 * Where a card's `link.url` goes. A path is a Canvas route; an http(s) URL
 * leaves Canvas. Any other value (`javascript:`, `//host`, a bare `#`) is not
 * a link, so a plugin cannot put a script or a dead arrow on a card.
 */
export function resolveCardLink(url: string | undefined): CardLink | null {
  if (!url) return null;
  if (url.startsWith("/") && !url.startsWith("//")) {
    return { kind: "internal", url };
  }
  if (/^https?:\/\//i.test(url)) return { kind: "external", url };
  return null;
}

/** The mark at the end of the headline: › inside Canvas, ↗ outside. */
export function CardLinkMark({ kind }: { kind: "internal" | "external" }) {
  const Icon = kind === "external" ? ArrowUpRight : ChevronRight;
  return (
    <Icon
      aria-hidden
      data-testid="metric-card-link-mark"
      className="ml-auto size-4 shrink-0 self-center text-muted"
    />
  );
}

/**
 * Makes the whole card the link: the anchor holds the title, and its
 * `::after` stretches over the card. The chart bars sit above it (`z-20`) and keep
 * their tooltips; everything else in the card is the link.
 */
export function FactoryCardLink({
  link,
  children,
}: {
  link: CardLink;
  children: ReactNode;
}) {
  const backendScopedPath = useBackendScopedPath();
  const className =
    "after:absolute after:inset-0 after:z-10 after:rounded-xl focus:outline-none focus-visible:after:ring-2 focus-visible:after:ring-focus";

  return link.kind === "internal" ? (
    <Link className={className} to={backendScopedPath(link.url)}>
      {children}
    </Link>
  ) : (
    <a
      className={className}
      href={link.url}
      target="_blank"
      rel="noopener noreferrer"
    >
      {children}
    </a>
  );
}
