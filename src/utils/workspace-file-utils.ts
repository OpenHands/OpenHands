import { HttpError } from "@openhands/typescript-client";
import { getGitPath } from "#/utils/get-git-path";

export type WorkspaceFileAccessErrorCode =
  "not_found" | "access_denied" | "binary_unsupported" | "unknown";

export class WorkspaceFileAccessError extends Error {
  readonly code: WorkspaceFileAccessErrorCode;

  readonly status?: number;

  constructor(
    code: WorkspaceFileAccessErrorCode,
    message: string,
    status?: number,
  ) {
    super(message);
    this.name = "WorkspaceFileAccessError";
    this.code = code;
    this.status = status;
  }
}

export const WORKSPACE_IMAGE_EXTENSIONS = new Set([
  "png",
  "jpg",
  "jpeg",
  "gif",
  "webp",
  "bmp",
  "ico",
  "svg",
  "avif",
]);

export const WORKSPACE_PDF_EXTENSIONS = new Set(["pdf"]);

// Extensions that cannot be round-tripped faithfully through the Cloud
// UTF-8 string file endpoint until OHE-3631 lands. Matches the Files tab's
// Cloud download withholding (images, PDFs, archives, Office docs, binaries).
const CLOUD_BINARY_EXTENSIONS = new Set([
  ...WORKSPACE_IMAGE_EXTENSIONS,
  ...WORKSPACE_PDF_EXTENSIONS,
  "zip",
  "tar",
  "gz",
  "tgz",
  "bz2",
  "xz",
  "7z",
  "rar",
  "docx",
  "doc",
  "xlsx",
  "xls",
  "pptx",
  "ppt",
  "odt",
  "bin",
  "wasm",
  "parquet",
  "sqlite",
  "db",
  "mp3",
  "mp4",
  "wav",
  "ogg",
  "webm",
  "woff",
  "woff2",
  "ttf",
  "otf",
  "eot",
  "exe",
  "dmg",
  "iso",
]);

export function getWorkspaceFileExtension(path: string): string {
  const idx = path.lastIndexOf(".");
  if (idx === -1) return "";
  return path.slice(idx + 1).toLowerCase();
}

export function guessWorkspaceFileMimeType(path: string): string {
  const ext = getWorkspaceFileExtension(path);
  switch (ext) {
    case "html":
    case "htm":
      return "text/html";
    case "css":
      return "text/css";
    case "js":
    case "mjs":
    case "cjs":
      return "text/javascript";
    case "json":
      return "application/json";
    case "md":
    case "markdown":
      return "text/markdown";
    case "csv":
      return "text/csv";
    case "tsv":
      return "text/tab-separated-values";
    case "xml":
      return "application/xml";
    case "svg":
      return "image/svg+xml";
    case "png":
      return "image/png";
    case "jpg":
    case "jpeg":
      return "image/jpeg";
    case "gif":
      return "image/gif";
    case "webp":
      return "image/webp";
    case "bmp":
      return "image/bmp";
    case "ico":
      return "image/x-icon";
    case "avif":
      return "image/avif";
    case "pdf":
      return "application/pdf";
    case "zip":
      return "application/zip";
    case "gz":
    case "tgz":
      return "application/gzip";
    case "tar":
      return "application/x-tar";
    default:
      return "text/plain";
  }
}

export function isLikelyBinaryBuffer(buffer: ArrayBuffer): boolean {
  // Same heuristic git uses: presence of a NUL byte in the first ~8KB.
  const view = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 8000));
  for (let i = 0; i < view.length; i += 1) {
    if (view[i] === 0) return true;
  }
  return false;
}

export function isKnownBinaryWorkspaceFile(path: string): boolean {
  return CLOUD_BINARY_EXTENSIONS.has(getWorkspaceFileExtension(path));
}

/**
 * Anchor a workspace-relative path against the conversation working directory
 * for the Cloud `/file` endpoint, which requires an absolute path. Paths that
 * are already absolute (e.g. `/tmp/report.md`) are preserved as-is.
 */
export function resolveCloudWorkspaceFilePath(
  relativePath: string,
  selectedRepository?: string | null,
  workingDir?: string | null,
): string {
  if (relativePath.startsWith("/")) {
    return relativePath;
  }
  const gitPath = getGitPath(selectedRepository, workingDir?.trim());
  const workspaceRoot = gitPath.startsWith("/") ? gitPath : `/${gitPath}`;
  return `${workspaceRoot}/${relativePath}`;
}

export function classifyHttpStatus(
  status: number | undefined,
): WorkspaceFileAccessErrorCode {
  if (status === 404) return "not_found";
  if (status === 401 || status === 403) return "access_denied";
  return "unknown";
}

function extractErrorStatus(error: unknown): number | undefined {
  if (error instanceof WorkspaceFileAccessError) {
    return error.status;
  }
  if (error instanceof HttpError) {
    return error.status;
  }
  if (error && typeof error === "object") {
    const candidate = error as {
      status?: unknown;
      response?: { status?: unknown };
    };
    if (typeof candidate.status === "number") {
      return candidate.status;
    }
    if (typeof candidate.response?.status === "number") {
      return candidate.response.status;
    }
  }
  return undefined;
}

export function classifyWorkspaceFileError(
  error: unknown,
): WorkspaceFileAccessErrorCode {
  if (error instanceof WorkspaceFileAccessError) {
    return error.code;
  }
  return classifyHttpStatus(extractErrorStatus(error));
}
