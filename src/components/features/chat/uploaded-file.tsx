import { LoaderCircle } from "lucide-react";
import { useTranslation } from "react-i18next";
import FileIcon from "#/icons/file.svg?react";
import { RemoveFileButton } from "./remove-file-button";
import { cn, getFileExtension } from "#/utils/utils";
import { I18nKey } from "#/i18n/declaration";

interface UploadedFileProps {
  file: File;
  onRemove: () => void;
  isLoading?: boolean;
  /** Upload progress percentage (0-100) while the file is being uploaded. */
  uploadProgress?: number;
}

export function UploadedFile({
  file,
  onRemove,
  isLoading = false,
  uploadProgress,
}: UploadedFileProps) {
  const { t } = useTranslation("openhands");
  const fileExtension = getFileExtension(file.name);
  const isUploading =
    uploadProgress !== undefined && uploadProgress >= 0 && uploadProgress < 100;
  const progressPercent = isUploading ? Math.round(uploadProgress) : null;

  return (
    <div className="group flex gap-2 rounded-lg bg-interactive-hover max-w-40 px-3 py-1 relative">
      <div className="flex flex-col justify-center gap-0.25">
        <RemoveFileButton
          onClick={onRemove}
          ariaLabel={t(I18nKey.CHAT_INTERFACE$REMOVE_FILE, {
            fileName: file.name,
          })}
        />
        <div className="flex items-center gap-2 w-full">
          <span
            className={cn(
              "text-sm font-normal leading-5 flex-1 max-w-34 truncate",
              isLoading ? "max-w-27 text-muted" : "text-contrast",
            )}
          >
            {file.name}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <FileIcon width={12} height={12} color="var(--oh-muted)" />
          <span className="text-4xs font-normal leading-5 text-muted">
            {fileExtension}
          </span>
        </div>
      </div>
      {isLoading && (
        <div className="flex items-center justify-center">
          <LoaderCircle
            className="animate-spin w-5 h-5"
            color="var(--oh-contrast)"
          />
        </div>
      )}
      {isUploading && progressPercent !== null && (
        <div
          className="absolute inset-x-3 bottom-0.5 flex flex-col gap-0.5"
          data-testid={`upload-progress-${file.name}`}
        >
          <div className="h-0.5 w-full overflow-hidden rounded-full bg-interactive-active">
            <div
              className="h-full w-(--upload-progress) rounded-full bg-primary transition-all duration-200 ease-out"
              style={
                {
                  "--upload-progress": `${progressPercent}%`,
                } as React.CSSProperties
              }
            />
          </div>
          <span className="text-4xs leading-3 text-muted">{`${progressPercent}%`}</span>
        </div>
      )}
    </div>
  );
}
