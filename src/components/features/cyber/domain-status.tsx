import { useTranslation } from "react-i18next";
import { Check, Clock, TriangleAlert } from "lucide-react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { I18nKey } from "#/i18n/declaration";
import {
  statusToneBadgeClassName,
  type StatusTone,
} from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

const STATUS: Record<
  CyberDomain["status"],
  { tone: StatusTone; labelKey: I18nKey; Icon: typeof Check }
> = {
  verified: {
    tone: "success",
    labelKey: I18nKey.CYBER$STATUS_VERIFIED,
    Icon: Check,
  },
  pending: {
    tone: "warning",
    labelKey: I18nKey.CYBER$STATUS_PENDING,
    Icon: Clock,
  },
  needs_attention: {
    tone: "danger",
    labelKey: I18nKey.CYBER$STATUS_NEEDS_ATTENTION,
    Icon: TriangleAlert,
  },
};

/** A domain's verification status, as a word with an icon: never color alone. */
export function DomainStatusBadge({
  status,
}: {
  status: CyberDomain["status"];
}) {
  const { t } = useTranslation("openhands");
  // A status this build does not know (a newer server) shows nothing
  // rather than breaking the page.
  const known = STATUS[status];
  if (!known) return null;
  const { tone, labelKey, Icon } = known;

  return (
    <span
      data-testid="cyber-domain-status"
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs whitespace-nowrap",
        statusToneBadgeClassName[tone],
      )}
    >
      <Icon className="size-3" aria-hidden />
      {t(labelKey)}
    </span>
  );
}

function sameDay(a: Date, b: Date): boolean {
  return a.toDateString() === b.toDateString();
}

const DATE_FORMAT = {
  month: "short",
  day: "numeric",
  year: "numeric",
} as const;
const TIME_FORMAT = { hour: "numeric", minute: "2-digit" } as const;

/** "Apr 2, 2027", in the reader's language. */
export function formatDomainDate(iso: string, language: string): string {
  return new Date(iso).toLocaleDateString(language, DATE_FORMAT);
}

/** When a domain's record was last looked up: "Today, 9:41 AM" or a date. */
export function useLastCheckedText(): (domain: CyberDomain) => string {
  const { t, i18n } = useTranslation("openhands");

  return (domain) => {
    if (!domain.last_checked_at) return t(I18nKey.CYBER$NEVER_CHECKED);
    const checked = new Date(domain.last_checked_at);
    if (!sameDay(checked, new Date()))
      return formatDomainDate(domain.last_checked_at, i18n.language);
    return t(I18nKey.CYBER$TODAY_AT, {
      time: checked.toLocaleTimeString(i18n.language, TIME_FORMAT),
    });
  };
}

/** The line under a hostname: who added it, and where its verification stands. */
export function useDomainMetaText(): (domain: CyberDomain) => string {
  const { t, i18n } = useTranslation("openhands");

  return (domain) => {
    const addedBy = t(
      domain.added_by_you
        ? I18nKey.CYBER$ADDED_BY_YOU
        : I18nKey.CYBER$ADDED_BY_TEAMMATE,
    );
    let standing = t(I18nKey.CYBER$DOMAIN_RECORD_REMOVED);
    if (domain.status === "pending") standing = t(I18nKey.CYBER$DOMAIN_WAITING);
    else if (domain.status === "verified" && domain.expires_at)
      standing = t(I18nKey.CYBER$DOMAIN_EXPIRES, {
        date: formatDomainDate(domain.expires_at, i18n.language),
      });
    return `${addedBy} · ${standing}`;
  };
}
