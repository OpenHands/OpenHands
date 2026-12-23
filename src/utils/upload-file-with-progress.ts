/**
 * Upload a file to the agent server with byte-level progress reporting.
 *
 * The SDK's `RemoteWorkspace.fileUpload` is fetch-based and does not expose
 * upload progress, so the attachment path uses a small XHR transport that
 * mirrors the same endpoint and header contract.
 */

export interface UploadFileWithProgressOptions {
  /** Agent server (or provisioned cloud runtime) base URL, without trailing slash. */
  host: string;
  conversationId: string;
  /** Session API key forwarded as `X-Session-API-Key`, when available. */
  apiKey?: string | null;
  file: File;
  destinationPath: string;
  /** Modern servers expose `/api/conversations/{id}/file/upload`; older ones use `?cid=`. */
  supportsRuntimeRoutesV1: boolean;
  /** Called with a 0-100 value as the upload progresses. */
  onProgress?: (percent: number) => void;
  signal?: AbortSignal;
}

const UPLOAD_TIMEOUT_MS = 60_000;

function extractErrorMessage(response: unknown, status: number): string {
  if (response && typeof response === "object" && "detail" in response) {
    const detail = (response as { detail?: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
  }
  return `File upload failed with status ${status}`;
}

export function uploadFileWithProgress({
  host,
  conversationId,
  apiKey,
  file,
  destinationPath,
  supportsRuntimeRoutesV1,
  onProgress,
  signal,
}: UploadFileWithProgressOptions): Promise<void> {
  // Resolve the endpoint against the backend like the SDK does. Backend hosts
  // may carry a path prefix or a fragment (e.g. `https://host/#local`), so
  // string concatenation would append the route to the fragment instead.
  const endpoint = supportsRuntimeRoutesV1
    ? `api/conversations/${encodeURIComponent(conversationId)}/file/upload`
    : "api/file/upload";
  const url = new URL(endpoint, `${host.replace(/\/+$/, "")}/`);
  if (!supportsRuntimeRoutesV1) {
    url.searchParams.set("cid", conversationId);
  }
  url.searchParams.set("path", destinationPath);

  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", url.toString());
    request.timeout = UPLOAD_TIMEOUT_MS;
    request.responseType = "json";
    if (apiKey) {
      request.setRequestHeader("X-Session-API-Key", apiKey);
    }

    request.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.min(100, (event.loaded / event.total) * 100));
      }
    };

    request.onload = () => {
      if (request.status >= 200 && request.status < 300) {
        onProgress?.(100);
        resolve();
        return;
      }
      reject(new Error(extractErrorMessage(request.response, request.status)));
    };

    request.onerror = () =>
      reject(new Error("Network error during file upload"));
    request.ontimeout = () => reject(new Error("File upload timed out"));
    request.onabort = () => reject(new Error("File upload was cancelled"));

    if (signal) {
      if (signal.aborted) {
        reject(new Error("File upload was cancelled"));
        return;
      }
      signal.addEventListener("abort", () => request.abort(), { once: true });
    }

    const formData = new FormData();
    formData.append("file", file, file.name);
    request.send(formData);
  });
}
