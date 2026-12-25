import { HttpError } from "@openhands/typescript-client";
import type { CloudRequestOptions } from "@openhands/typescript-client/clients";
import type { Backend } from "../backend-registry/types";
import {
  activeOrgForBackend,
  createCloudClientForRuntime,
  createCloudClient,
} from "./client";
import { recordOrganizationSuspension } from "./organization-suspension-store";

export interface CloudProxyRequest {
  backend: Backend;
  method: CloudRequestOptions["method"];
  path: string;
  body?: unknown;
  headers?: Record<string, string>;
  timeoutSeconds?: number;
  hostOverride?: string;
  authMode?: "bearer" | "session-api-key" | "none";
  sessionApiKey?: string | null;
  responseType?: "blob" | "arrayBuffer";
  /**
   * The organization captured when the user confirmed the action. Omit it to
   * use the backend's active organization at call time.
   */
  orgId?: string | null;
}

export interface CloudProxyStreamRequest extends Omit<
  CloudProxyRequest,
  "responseType" | "timeoutSeconds"
> {
  signal?: AbortSignal;
}

function requestOrgId(req: Pick<CloudProxyRequest, "backend" | "orgId">) {
  return req.orgId !== undefined ? req.orgId : activeOrgForBackend(req.backend);
}

function requestAuthHeaders(
  req: CloudProxyRequest | CloudProxyStreamRequest,
): Record<string, string> {
  const mode = req.authMode ?? "bearer";
  if (mode === "none") return {};
  if (mode === "session-api-key") {
    return req.sessionApiKey ? { "X-Session-API-Key": req.sessionApiKey } : {};
  }
  return req.backend.apiKey
    ? { Authorization: `Bearer ${req.backend.apiKey}` }
    : {};
}

function requestHeaders(
  req: CloudProxyRequest | CloudProxyStreamRequest,
): Record<string, string> | undefined {
  const orgId = requestOrgId(req);
  const headers = {
    ...(orgId ? { "X-Org-Id": orgId } : {}),
    ...(req.headers ?? {}),
  };
  return Object.keys(headers).length > 0 ? headers : undefined;
}

function streamRequestHeaders(
  req: CloudProxyStreamRequest,
): Record<string, string> {
  return {
    ...requestAuthHeaders(req),
    ...requestHeaders(req),
  };
}

async function streamError(response: Response): Promise<HttpError> {
  let rawBody: string;
  try {
    rawBody = await response.text();
  } catch {
    rawBody = "";
  }
  let parsedBody: unknown = rawBody;
  if (rawBody) {
    try {
      parsedBody = JSON.parse(rawBody);
    } catch {
      parsedBody = rawBody;
    }
  }
  return new HttpError(
    response.status,
    response.statusText,
    parsedBody,
    `Cloud proxy stream failed (${response.status} ${response.statusText})${
      rawBody ? `: ${rawBody}` : ""
    }`,
  );
}

export async function callCloudProxy<TResponse = unknown>(
  req: CloudProxyRequest,
): Promise<TResponse> {
  const client = req.hostOverride
    ? createCloudClientForRuntime(req.backend, req.orgId)
    : createCloudClient(req.backend, req.orgId);
  const orgId = requestOrgId(req);
  try {
    return await client.request<TResponse>({
      method: req.method,
      path: req.path,
      body: req.body,
      headers: requestHeaders(req),
      timeoutSeconds: req.timeoutSeconds,
      hostOverride: req.hostOverride,
      authMode:
        req.authMode === undefined || req.authMode === "bearer"
          ? "bearer"
          : req.authMode,
      sessionApiKey: req.sessionApiKey,
      responseType: req.responseType,
    });
  } catch (error) {
    recordOrganizationSuspension(req.backend.id, orgId, error);
    throw error;
  }
}

export async function callCloudProxyStream(
  req: CloudProxyStreamRequest,
): Promise<Response> {
  const orgId = requestOrgId(req);
  const host = (req.hostOverride ?? req.backend.host).replace(/\/+$/, "");

  try {
    const response = await fetch(`${host}${req.path}`, {
      method: req.method,
      headers: streamRequestHeaders(req),
      body:
        req.body !== undefined && req.method !== "GET"
          ? JSON.stringify(req.body)
          : undefined,
      signal: req.signal,
    });
    if (!response.ok) throw await streamError(response);
    return response;
  } catch (error) {
    recordOrganizationSuspension(req.backend.id, orgId, error);
    throw error;
  }
}
