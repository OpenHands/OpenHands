import { describe, expect, it, vi } from "vitest";
import { uploadFileWithProgress } from "#/utils/upload-file-with-progress";

class FakeXhr {
  static instances: FakeXhr[] = [];

  method = "";
  url = "";
  status = 200;
  response: unknown = null;
  timeout = 0;
  responseType = "";
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  ontimeout: (() => void) | null = null;
  onabort: (() => void) | null = null;
  upload: { onprogress: ((event: ProgressEvent) => void) | null } = {
    onprogress: null,
  };
  headers: Record<string, string> = {};

  constructor() {
    FakeXhr.instances.push(this);
  }

  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }

  setRequestHeader(name: string, value: string) {
    this.headers[name] = value;
  }

  send() {
    this.upload.onprogress?.({
      lengthComputable: true,
      loaded: 42,
      total: 100,
    } as ProgressEvent);
    this.onload?.();
  }

  abort() {
    this.onabort?.();
  }
}

describe("uploadFileWithProgress", () => {
  const makeFile = () => new File(["data"], "notes.txt");

  it("resolves the conversation route against a backend with a fragment", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    FakeXhr.instances = [];

    await uploadFileWithProgress({
      host: "https://agent.example/#local",
      conversationId: "conv-1",
      apiKey: "key-1",
      file: makeFile(),
      destinationPath: "/workspace/notes.txt",
      supportsRuntimeRoutesV1: true,
    });

    const request = FakeXhr.instances[0];
    const url = new URL(request.url);
    expect(request.method).toBe("POST");
    expect(url.origin).toBe("https://agent.example");
    expect(url.pathname).toBe("/api/conversations/conv-1/file/upload");
    expect(url.searchParams.get("path")).toBe("/workspace/notes.txt");
    expect(url.hash).toBe("");
    expect(request.headers["X-Session-API-Key"]).toBe("key-1");
    vi.unstubAllGlobals();
  });

  it("uses the server-wide route with cid for legacy servers", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    FakeXhr.instances = [];

    await uploadFileWithProgress({
      host: "https://agent.example/prefix",
      conversationId: "conv-2",
      file: makeFile(),
      destinationPath: "/workspace/notes.txt",
      supportsRuntimeRoutesV1: false,
    });

    const request = FakeXhr.instances[0];
    const url = new URL(request.url);
    expect(url.pathname).toBe("/prefix/api/file/upload");
    expect(url.searchParams.get("cid")).toBe("conv-2");
    expect(url.searchParams.get("path")).toBe("/workspace/notes.txt");
    vi.unstubAllGlobals();
  });

  it("reports progress and completes at 100", async () => {
    vi.stubGlobal("XMLHttpRequest", FakeXhr);
    FakeXhr.instances = [];
    const onProgress = vi.fn();

    await uploadFileWithProgress({
      host: "https://agent.example",
      conversationId: "conv-3",
      file: makeFile(),
      destinationPath: "/workspace/notes.txt",
      supportsRuntimeRoutesV1: true,
      onProgress,
    });

    expect(onProgress).toHaveBeenNthCalledWith(1, 42);
    expect(onProgress).toHaveBeenLastCalledWith(100);
    vi.unstubAllGlobals();
  });
});
