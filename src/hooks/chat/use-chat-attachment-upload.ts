import { useCallback, useEffect, useRef } from "react";

export type ChatAttachmentUploadOptions = {
  fromPaste?: boolean;
};
import { isFileImage } from "#/utils/is-file-image";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { validateFiles } from "#/utils/file-validation";
import { processFiles, processImages } from "#/utils/file-processing";
import { useConversationStore } from "#/stores/conversation-store";

/**
 * Shared attachment pipeline for home and conversation chat inputs.
 */
export function useChatAttachmentUpload() {
  const {
    images,
    files,
    addImages,
    addFiles,
    addFileLoading,
    removeFileLoading,
    addImageLoading,
    removeImageLoading,
    markImagesAsPasted,
  } = useConversationStore();

  // Bumped on unmount so results from a composer that is gone are dropped.
  const generationRef = useRef(0);
  useEffect(
    () => () => {
      generationRef.current += 1;
    },
    [],
  );

  const handleUpload = useCallback(
    async (selectedFiles: File[], _options?: ChatAttachmentUploadOptions) => {
      // File reads outlive the composer: leaving it clears the store, and a
      // read that settles afterwards must not repopulate another composer's
      // attachments, clear its loading markers, or toast a stale error.
      const generation = generationRef.current;
      const isCurrent = () => generationRef.current === generation;
      const validation = validateFiles(selectedFiles, [...images, ...files]);

      if (!validation.isValid) {
        displayErrorToast(`Error: ${validation.errorMessage}`);
        return;
      }

      const validFiles = selectedFiles.filter((f) => !isFileImage(f));
      const validImages = selectedFiles.filter((f) => isFileImage(f));

      if (validImages.length > 0) {
        markImagesAsPasted(validImages.map((image) => image.name));
      }

      validFiles.forEach((file) => addFileLoading(file.name));
      validImages.forEach((image) => addImageLoading(image.name));

      try {
        const [fileResults, imageResults] = await Promise.all([
          processFiles(validFiles),
          processImages(validImages),
        ]);
        if (!isCurrent()) return;

        if (fileResults.successful.length > 0) {
          addFiles(fileResults.successful);
          fileResults.successful.forEach((file) =>
            removeFileLoading(file.name),
          );
        }

        if (imageResults.successful.length > 0) {
          addImages(imageResults.successful);
          imageResults.successful.forEach((image) =>
            removeImageLoading(image.name),
          );
        }

        fileResults.failed.forEach(({ file, error }) => {
          removeFileLoading(file.name);
          displayErrorToast(
            `Failed to process file ${file.name}: ${error.message}`,
          );
        });

        imageResults.failed.forEach(({ file, error }) => {
          removeImageLoading(file.name);
          displayErrorToast(
            `Failed to process image ${file.name}: ${error.message}`,
          );
        });
      } catch {
        if (!isCurrent()) return;
        validFiles.forEach((file) => removeFileLoading(file.name));
        validImages.forEach((image) => removeImageLoading(image.name));
        displayErrorToast(
          "An unexpected error occurred while processing files",
        );
      }
    },
    [
      images,
      files,
      addImages,
      addFiles,
      addFileLoading,
      removeFileLoading,
      addImageLoading,
      removeImageLoading,
      markImagesAsPasted,
    ],
  );

  return { handleUpload };
}
