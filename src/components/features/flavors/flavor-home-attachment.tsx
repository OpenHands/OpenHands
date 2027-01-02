import React from "react";
import { useTranslation } from "react-i18next";
import { TriangleAlert, Upload } from "lucide-react";
import type { FlavorHomeAttachment } from "#/flavors/types";
import { composerChipSelectedClassName } from "#/utils/form-control-classes";
import { statusToneBannerClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

interface FlavorHomeAttachButtonProps {
  attachment: FlavorHomeAttachment;
  disabled: boolean;
  onFiles: (files: File[]) => void;
}

/** The control in a flavor's message box that adds the file its home asks for. */
export function FlavorHomeAttachButton({
  attachment,
  disabled,
  onFiles,
}: FlavorHomeAttachButtonProps) {
  const { t } = useTranslation("openhands");
  const inputRef = React.useRef<HTMLInputElement>(null);

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={attachment.accept}
        className="hidden"
        data-testid="flavor-home-file-input"
        onChange={(event) => {
          onFiles(Array.from(event.target.files ?? []));
          // The same file can be chosen again after it was removed.
          if (inputRef.current) inputRef.current.value = "";
        }}
      />
      <button
        type="button"
        data-testid="flavor-home-add-file"
        disabled={disabled}
        className={cn(composerChipSelectedClassName, "h-7 shrink-0")}
        onClick={() => inputRef.current?.click()}
      >
        <Upload className="size-3.5" aria-hidden />
        {t(attachment.labelKey)}
      </button>
      <span className="truncate text-xs text-muted">
        {t(attachment.hintKey)}
      </span>
    </>
  );
}

/** Takes the message box's place while a file is dragged across the home. */
export function FlavorHomeDropZone({
  attachment,
}: {
  attachment: FlavorHomeAttachment;
}) {
  const { t } = useTranslation("openhands");

  return (
    <div
      data-testid="flavor-home-drop-zone"
      className="flex h-40 w-full flex-col items-center justify-center gap-2 rounded-composer border-2 border-dashed border-focus bg-surface-raised"
    >
      <Upload className="size-4 text-muted" aria-hidden />
      <span className="text-sm font-medium text-foreground">
        {t(attachment.dropTitleKey)}
      </span>
      <span className="text-xs text-muted">{t(attachment.hintKey)}</span>
    </div>
  );
}

/** Says that a file was not added, and which kind can be. */
export function FlavorHomeFileRejected({
  attachment,
}: {
  attachment: FlavorHomeAttachment;
}) {
  const { t } = useTranslation("openhands");

  return (
    <p
      role="alert"
      className={cn(
        "flex w-full items-start gap-2 rounded-lg border px-3 py-2 text-sm",
        statusToneBannerClassName.danger,
      )}
    >
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span>
        <strong className="font-semibold">
          {t(attachment.rejectedTitleKey)}
        </strong>{" "}
        {t(attachment.rejectedBodyKey)}
      </span>
    </p>
  );
}
