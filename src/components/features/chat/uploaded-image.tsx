import React from "react";
import { LoaderCircle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { PastedImageUploadAsFileButton } from "./pasted-image-upload-as-file-button";
import { RemoveFileButton } from "./remove-file-button";

interface UploadedImageProps {
  image: File;
  onRemove: () => void;
  isLoading?: boolean;
  showUploadAsFileToggle?: boolean;
  uploadAsFileActive?: boolean;
  onToggleUploadAsFile?: () => void;
  /** Upload progress percentage (0-100) for images submitted as files. */
  uploadProgress?: number;
}

export function UploadedImage({
  image,
  onRemove,
  isLoading = false,
  showUploadAsFileToggle = false,
  uploadAsFileActive = false,
  onToggleUploadAsFile,
  uploadProgress,
}: UploadedImageProps) {
  const { t } = useTranslation("openhands");
  const isUploading =
    uploadProgress !== undefined && uploadProgress >= 0 && uploadProgress < 100;
  const progressPercent = isUploading ? Math.round(uploadProgress) : null;
  const [imageUrl, setImageUrl] = React.useState<string>("");

  React.useEffect(() => {
    // Create object URL for image preview
    const url = URL.createObjectURL(image);
    setImageUrl(url);

    // Cleanup function to revoke object URL
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [image]);

  return (
    <div className="group relative flex h-12.25 w-12.75 min-h-12.25 min-w-12.75 items-center justify-center rounded-lg bg-interactive-hover">
      {isLoading ? (
        <LoaderCircle
          className="animate-spin w-5 h-5"
          color="var(--oh-contrast)"
        />
      ) : (
        imageUrl && (
          <img
            src={imageUrl}
            alt={image.name}
            className="h-full w-full rounded-lg object-cover"
          />
        )
      )}
      <RemoveFileButton
        onClick={onRemove}
        ariaLabel={t(I18nKey.BUTTON$REMOVE_IMAGE)}
      />
      {showUploadAsFileToggle && onToggleUploadAsFile && (
        <PastedImageUploadAsFileButton
          active={uploadAsFileActive}
          onToggle={onToggleUploadAsFile}
        />
      )}
      {isUploading && progressPercent !== null && (
        <div
          className="absolute inset-x-0.5 bottom-0.5 flex flex-col gap-0.5"
          data-testid={`upload-progress-${image.name}`}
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
        </div>
      )}
    </div>
  );
}
