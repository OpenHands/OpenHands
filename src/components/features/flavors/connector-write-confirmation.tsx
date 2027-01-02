import { useTranslation } from "react-i18next";
import { Plug } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { describeConnectorCall, humanizeName } from "#/flavors/connector-call";
import { I18nKey } from "#/i18n/declaration";
import { isApplePlatform } from "#/utils/utils";

/** Enough to check what is about to be sent, without filling the chat. */
const MAX_DETAILS = 6;

/** The same shortcut the general confirmation uses. */
const ALLOW_SHORTCUT = { apple: "⌘↩", other: "Ctrl+↩" } as const;

interface ConnectorWriteConfirmationProps {
  toolName: string;
  /** The values the agent is about to send, as it gave them. */
  data: Record<string, unknown>;
  onAllow: () => void;
  onDeny: () => void;
}

function detailText(value: unknown): string {
  return typeof value === "string" ? value : JSON.stringify(value);
}

/**
 * Asks before an agent writes to a connected system: which system, which
 * action, and the values it would send. Nothing is sent until "Allow once".
 */
export default function ConnectorWriteConfirmation({
  toolName,
  data,
  onAllow,
  onDeny,
}: ConnectorWriteConfirmationProps) {
  const { t } = useTranslation("openhands");
  const { connector, action } = describeConnectorCall(toolName);
  const shortcut = ALLOW_SHORTCUT[isApplePlatform() ? "apple" : "other"];
  const details = Object.entries(data)
    .filter(
      ([, value]) => value !== null && value !== undefined && value !== "",
    )
    .slice(0, MAX_DETAILS);

  return (
    <section
      data-testid="connector-write-confirmation"
      className="mt-4 flex flex-col gap-4 rounded-xl border border-border bg-base-secondary p-4"
    >
      <h3 className="flex items-center gap-2 text-sm font-semibold text-foreground">
        <Plug className="size-4 shrink-0" aria-hidden />
        {connector
          ? t(I18nKey.FLAVOR$CONNECTOR_WRITE_TITLE, { connector })
          : t(I18nKey.FLAVOR$CONNECTOR_WRITE_TITLE_GENERIC)}
      </h3>
      <dl className="grid grid-cols-3 gap-x-4 gap-y-1.5 text-sm">
        <dt className="text-muted">
          {t(I18nKey.FLAVOR$CONNECTOR_WRITE_ACTION)}
        </dt>
        <dd className="col-span-2 text-foreground">{action}</dd>
        {details.map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="break-words text-muted">{humanizeName(name)}</dt>
            <dd className="col-span-2 line-clamp-3 break-words text-foreground">
              {detailText(value)}
            </dd>
          </div>
        ))}
      </dl>
      <p className="text-xs text-muted">
        {connector
          ? t(I18nKey.FLAVOR$CONNECTOR_WRITE_NOTE, { connector })
          : t(I18nKey.FLAVOR$CONNECTOR_WRITE_NOTE_GENERIC)}
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <BrandButton
          type="button"
          variant="primary"
          testId="connector-write-allow"
          onClick={onAllow}
        >
          <span className="flex items-center gap-2">
            {t(I18nKey.FLAVOR$CONNECTOR_WRITE_ALLOW)}
            <kbd className="rounded border border-border px-1 text-xs">
              {shortcut}
            </kbd>
          </span>
        </BrandButton>
        <BrandButton
          type="button"
          variant="secondary"
          testId="connector-write-deny"
          onClick={onDeny}
        >
          {t(I18nKey.FLAVOR$CONNECTOR_WRITE_DENY)}
        </BrandButton>
      </div>
    </section>
  );
}
