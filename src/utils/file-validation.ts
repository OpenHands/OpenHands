import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  getEmbeddedImagePayloadLimitBytes,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  isImageAttachment,
} from "#/utils/provider-upload-limits";

export interface FileValidationResult {
  isValid: boolean;
  errorMessage?: string;
  oversizedFiles?: string[];
}

/**
 * The ceilings applied to attachments.
 *
 * `imageLimitBytes` is the provider's documented limit for an image and
 * `attachmentLimitBytes` covers every other file type, which the provider
 * never receives inline. Both are exposed in megabytes so an error message can
 * name the number the user is held to instead of a hard-coded constant.
 */
export interface UploadLimits {
  imageLimitBytes: number;
  imageLimitMb: number;
  attachmentLimitBytes: number;
  attachmentLimitMb: number;
  /** The provider the image limit came from, or null for the default limit. */
  provider: string | null;
}

const ATTACHMENT_LIMIT_BYTES = DEFAULT_ATTACHMENT_LIMIT_MB * 1024 * 1024;

/**
 * Render a megabyte value for a user-facing message.
 *
 * The embedded-image ceiling is derived from the frame budget, so it is not a
 * round number (`2.8999996...`); printing it raw puts that in the error the
 * user reads. Whole values stay whole ("5MB") and fractions get one decimal.
 */
function formatMegabytes(mb: number): string {
  const rounded = Number(mb.toFixed(1));
  return Number.isInteger(rounded) ? `${rounded}MB` : `${rounded.toFixed(1)}MB`;
}

/**
 * Resolve the upload limits for a provider.
 *
 * A provider with no documented image limit falls back to the default limit,
 * so an incomplete provider table can only make the limit stricter than the
 * provider allows, never more permissive.
 */
export function resolveUploadLimits(provider?: string | null): UploadLimits {
  return {
    imageLimitBytes: getProviderImageLimitBytes(provider),
    imageLimitMb: getProviderImageLimitMb(provider),
    attachmentLimitBytes: ATTACHMENT_LIMIT_BYTES,
    attachmentLimitMb: DEFAULT_ATTACHMENT_LIMIT_MB,
    provider: provider ?? null,
  };
}

/**
 * The limit that applies to a single file, given its type.
 */
function limitForFile(
  file: File,
  limits: UploadLimits,
): {
  limitBytes: number;
  limitMb: number;
} {
  return isImageAttachment(file)
    ? { limitBytes: limits.imageLimitBytes, limitMb: limits.imageLimitMb }
    : {
        limitBytes: limits.attachmentLimitBytes,
        limitMb: limits.attachmentLimitMb,
      };
}

/**
 * Validate individual file sizes against the limit that applies to each file.
 *
 * An image is held to the provider's limit and any other file to the generic
 * attachment limit, so the reported ceiling is the one the file was actually
 * measured against.
 */
export function validateIndividualFileSizes(
  files: File[],
  limits: UploadLimits = resolveUploadLimits(),
): FileValidationResult {
  const oversized = files
    .map((file) => ({ file, limit: limitForFile(file, limits) }))
    .filter(({ file, limit }) => file.size > limit.limitBytes);

  if (oversized.length > 0) {
    const fileNames = oversized.map(({ file }) => file.name);
    // One message per limit, so the user sees both the images that were too
    // large for the provider and the files that were too large outright.
    const byLimit = new Map<number, string[]>();
    for (const { file, limit } of oversized) {
      const names = byLimit.get(limit.limitMb) ?? [];
      names.push(file.name);
      byLimit.set(limit.limitMb, names);
    }
    const provider = limits.provider;
    const message = [...byLimit.entries()]
      .map(
        ([limitMb, names]) =>
          `Files exceeding ${formatMegabytes(limitMb)} are not allowed${
            provider ? ` for ${provider}` : ""
          }: ${names.join(", ")}`,
      )
      .join(" ");

    return {
      isValid: false,
      errorMessage: message,
      oversizedFiles: fileNames,
    };
  }

  return { isValid: true };
}

/**
 * The combined ceiling for a selection: the most permissive limit that applies
 * to any file in it.
 *
 * Each file is already held to its own limit individually, so the aggregate
 * only has to stop a selection whose *total* is unreasonable. It must not be
 * stricter than the roomiest file allows, or a single image the provider
 * accepts would be rejected by the aggregate — that was the bug a flat 3MB
 * aggregate caused on a provider that allows more.
 *
 * Summing the per-file ceilings would instead make this check unreachable: a
 * selection whose every file passed individually can never exceed the sum of
 * those same ceilings. Taking the maximum keeps the check meaningful while
 * staying consistent with the individual one.
 *
 * The ceiling is derived from the files being **added**, never from the ones
 * already attached. Existing files were accepted against their own limits, and
 * an already-attached image must not raise the ceiling a new PDF is measured
 * against: the provider never receives that PDF, so the generic attachment
 * limit still bounds it.
 */
function aggregateLimitFor(
  files: File[],
  limits: UploadLimits,
): {
  limitBytes: number;
  limitMb: number;
} {
  const limitMb = files.reduce(
    (widest, file) => Math.max(widest, limitForFile(file, limits).limitMb),
    limits.attachmentLimitMb,
  );
  return { limitBytes: limitMb * 1024 * 1024, limitMb };
}

/**
 * Validate the combined size of the new and existing files.
 */
export function validateTotalFileSize(
  newFiles: File[],
  existingFiles: File[] = [],
  limits: UploadLimits = resolveUploadLimits(),
): FileValidationResult {
  const currentTotalSize = existingFiles.reduce(
    (sum, file) => sum + file.size,
    0,
  );
  const newFilesSize = newFiles.reduce((sum, file) => sum + file.size, 0);
  const totalSize = currentTotalSize + newFilesSize;

  const { limitBytes, limitMb } = aggregateLimitFor(newFiles, limits);

  if (totalSize > limitBytes) {
    const totalSizeMB = (totalSize / (1024 * 1024)).toFixed(1);
    return {
      isValid: false,
      errorMessage: `Total file size would be ${totalSizeMB}MB, exceeding the ${limitMb}MB limit. Please select fewer or smaller files.`,
    };
  }

  return { isValid: true };
}

/**
 * Validate both individual and total file sizes against the limits.
 */
export function validateFiles(
  newFiles: File[],
  existingFiles: File[] = [],
  limits: UploadLimits = resolveUploadLimits(),
): FileValidationResult {
  // First check individual file sizes
  const individualValidation = validateIndividualFileSizes(newFiles, limits);
  if (!individualValidation.isValid) {
    return individualValidation;
  }

  // Then check the combined size against the summed per-file ceilings.
  return validateTotalFileSize(newFiles, existingFiles, limits);
}

/**
 * Validate the images that will be embedded in one message.
 *
 * Every embedded image travels in the same chat event, so the payload of all
 * of them has to fit in one WebSocket frame. Checking each image on its own
 * (what `validateIndividualFileSizes` does) lets two images that are fine
 * individually exceed the frame together — and the agent server answers an
 * oversized frame by dropping the connection, which then repeats on every
 * replay because the event is already persisted.
 *
 * The ceiling is the transport bound, not the provider's limit: a provider may
 * accept an image far larger than 3MB, but the frame cannot carry one that
 * encodes past MAX_EMBEDDED_IMAGE_BYTES.
 */
export function validateEmbeddedImages(
  images: File[],
  limits: UploadLimits = resolveUploadLimits(),
): FileValidationResult {
  const embedLimitBytes = getEmbeddedImagePayloadLimitBytes(limits);
  const embedLimits: UploadLimits = {
    ...limits,
    imageLimitBytes: embedLimitBytes,
    imageLimitMb: embedLimitBytes / (1024 * 1024),
  };

  const individualValidation = validateIndividualFileSizes(images, embedLimits);
  if (!individualValidation.isValid) {
    return individualValidation;
  }

  const totalBytes = images.reduce((sum, image) => sum + image.size, 0);
  if (totalBytes <= embedLimitBytes) {
    return { isValid: true };
  }

  const totalMb = (totalBytes / (1024 * 1024)).toFixed(1);
  return {
    isValid: false,
    errorMessage: `Embedded images total ${totalMb}MB, exceeding the ${formatMegabytes(
      embedLimitBytes / (1024 * 1024),
    )} limit for embedded images. Please attach fewer images.`,
    oversizedFiles: images.map((image) => image.name),
  };
}
