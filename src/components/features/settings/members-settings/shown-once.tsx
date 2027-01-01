import React from "react";
import { useTranslation } from "react-i18next";
import { Check, Copy } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

interface ShownOnceProps {
  /** The secret value: an invite link or an agent key. */
  value: string;
  /** Says what it is; also the field's label. */
  title: string;
  copyLabel: string;
  shownOnceNote: string;
  /** The box is `testId`, its buttons `<testId>-copy` and `<testId>-done`. */
  testId: string;
  valueTestId: string;
  onDone: () => void;
}

/**
 * A new invite link or agent key. The host keeps only a digest of its
 * secret, so this is the one time it can be shown.
 */
export function ShownOnce({
  value,
  title,
  copyLabel,
  shownOnceNote,
  testId,
  valueTestId,
  onDone,
}: ShownOnceProps) {
  const { t } = useTranslation("openhands");
  const field = React.useRef<HTMLInputElement>(null);
  const [copyState, setCopyState] = React.useState<
    "idle" | "copied" | "failed"
  >("idle");

  const copy = async () => {
    try {
      // Browsers keep the clipboard to HTTPS and localhost.
      await navigator.clipboard.writeText(value);
      setCopyState("copied");
    } catch {
      field.current?.focus();
      field.current?.select();
      setCopyState("failed");
    }
  };

  return (
    <div data-testid={testId} className="flex flex-col gap-2">
      <p className="text-sm text-content-2">{title}</p>
      <div className="flex items-center gap-2">
        <input
          ref={field}
          data-testid={valueTestId}
          readOnly
          value={value}
          aria-label={title}
          onFocus={(event) => event.currentTarget.select()}
          className={cn(formControlFieldClassName, "min-w-0 flex-1 font-mono")}
        />
        <BrandButton
          testId={`${testId}-copy`}
          type="button"
          variant="secondary"
          onClick={copy}
          startContent={
            copyState === "copied" ? (
              <Check aria-hidden className="size-4" />
            ) : (
              <Copy aria-hidden className="size-4" />
            )
          }
        >
          {copyState === "copied" ? t(I18nKey.MEMBERS$COPIED) : copyLabel}
        </BrandButton>
      </div>
      <p className="text-xs text-muted">
        {copyState === "failed"
          ? t(I18nKey.MEMBERS$COPY_FAILED)
          : shownOnceNote}
      </p>
      <div>
        <BrandButton
          testId={`${testId}-done`}
          type="button"
          variant="primary"
          onClick={onDone}
        >
          {t(I18nKey.MEMBERS$DONE)}
        </BrandButton>
      </div>
    </div>
  );
}
