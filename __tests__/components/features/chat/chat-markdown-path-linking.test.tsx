import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { HttpError } from "@openhands/typescript-client";
import ConversationService from "#/api/conversation-service/conversation-service.api";
import {
  setActiveSelection,
  setRegisteredBackends,
  __resetActiveStoreForTests,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { ChatMessage } from "#/components/features/chat/chat-message";
import {
  WorkspaceFilesForChatContext,
  WorkspaceFilesForChatProvider,
} from "#/components/features/chat/chat-markdown-path-code";
import {
  CONVERSATION_QUERY_KEYS,
  SETTINGS_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { useFilesTabStore } from "#/stores/files-tab-store";
import { server } from "#/mocks/node";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { downloadBlob } from "#/utils/utils";

const openWorkspaceFile = vi.fn();

vi.mock("#/services/canvas-ui", () => ({
  openWorkspaceFile: (...args: unknown[]) => openWorkspaceFile(...args),
}));

let mockConversationId: string | undefined = "conv-1";
vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: mockConversationId }),
}));

vi.mock("#/hooks/use-runtime-is-ready", () => ({
  useRuntimeIsReady: () => true,
}));

const readCloudConversationFileMock = vi.fn();
const listCloudConversationFilesMock = vi.fn();
vi.mock("#/api/cloud/conversation-service.api", async (importOriginal) => {
  const real =
    await importOriginal<
      typeof import("#/api/cloud/conversation-service.api")
    >();
  return {
    ...real,
    readCloudConversationFile: (...args: unknown[]) =>
      readCloudConversationFileMock(...args),
    listCloudConversationFiles: (...args: unknown[]) =>
      listCloudConversationFilesMock(...args),
  };
});

vi.mock("#/utils/custom-toast-handlers", async (importOriginal) => {
  const real =
    await importOriginal<typeof import("#/utils/custom-toast-handlers")>();
  return {
    ...real,
    displayErrorToast: vi.fn(),
  };
});

vi.mock("#/utils/utils", async (importOriginal) => {
  const real = await importOriginal<typeof import("#/utils/utils")>();
  return {
    ...real,
    downloadBlob: vi.fn(),
  };
});

const WORKSPACE_FILES = ["test.md", "motivational_message.md", "src/app.ts"];

function renderAgentMessage(
  message: string,
  files: string[] = WORKSPACE_FILES,
) {
  return render(
    <WorkspaceFilesForChatContext.Provider value={files}>
      <ChatMessage type="agent" message={message} />
    </WorkspaceFilesForChatContext.Provider>,
  );
}

describe("assistant chat Markdown path linking", () => {
  beforeEach(() => {
    mockConversationId = "conv-1";
    openWorkspaceFile.mockClear();
    ConversationService.setCurrentConversation(null);
    useFilesTabStore.setState({
      selectedPath: null,
      selectedConversationId: null,
      openPaths: [],
    });
  });

  it("opens the Files drawer when an existing workspace path is clicked", async () => {
    const user = userEvent.setup();

    renderAgentMessage("Created `test.md`");

    await user.click(screen.getByTestId("markdown-file-path-link"));

    expect(openWorkspaceFile).toHaveBeenCalledWith("test.md", "conv-1");
  });

  it("opens the Files drawer for bold-emphasized existing paths", async () => {
    const user = userEvent.setup();

    renderAgentMessage(
      "The file **motivational_message.md** has been created with an inspiring quote.",
    );

    await user.click(screen.getByTestId("markdown-file-path-link"));

    expect(openWorkspaceFile).toHaveBeenCalledWith(
      "motivational_message.md",
      "conv-1",
    );
  });

  it("links absolute nested working-dir paths using ConversationService working_dir", async () => {
    const user = userEvent.setup();
    ConversationService.setCurrentConversation({
      id: "conv-1",
      workspace: { working_dir: "/workspace/project/packages/app" },
    } as never);

    renderAgentMessage("See `/workspace/project/packages/app/src/index.ts`", [
      "src/index.ts",
    ]);

    await user.click(screen.getByTestId("markdown-file-path-link"));

    expect(openWorkspaceFile).toHaveBeenCalledWith("src/index.ts", "conv-1");
  });

  it("does not link paths that are not in the workspace", () => {
    renderAgentMessage("Send me exactly same text - profile.md");

    expect(
      screen.queryByTestId("markdown-file-path-link"),
    ).not.toBeInTheDocument();
    expect(screen.getByText(/profile\.md/)).toBeInTheDocument();
  });

  it("does not link missing backtick paths either", () => {
    renderAgentMessage("See `profile.md` please");

    expect(
      screen.queryByTestId("markdown-file-path-link"),
    ).not.toBeInTheDocument();
    expect(screen.getByText("profile.md").tagName).toBe("CODE");
  });

  it("keeps path code nested in a Markdown link as plain code", () => {
    renderAgentMessage("See [`src/app.ts`](https://example.com)");

    expect(
      screen.queryByTestId("markdown-file-path-link"),
    ).not.toBeInTheDocument();
    expect(screen.getByText("src/app.ts").tagName).toBe("CODE");
  });

  it("does not link ordinary dotted / non-path inline code", () => {
    renderAgentMessage("Use `console.log` and `v1.2.3`");

    expect(
      screen.queryByTestId("markdown-file-path-link"),
    ).not.toBeInTheDocument();
  });
});

describe("reply direct file download and open (MSW)", () => {
  function makeQueryClient(
    conversationId = "conv-1",
    backendId = "local-test",
    orgId: string | null = null,
  ) {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const conversation = {
      id: conversationId,
      conversation_url: `http://localhost:8000/api/conversations/${conversationId}`,
      session_api_key: "secret-session-token",
      workspace: { working_dir: "/workspace/project" },
      execution_status: "idle",
      sandbox_status: "RUNNING",
    };
    client.setQueryData(
      CONVERSATION_QUERY_KEYS.detail(conversationId, backendId, orgId),
      conversation,
    );
    client.setQueryData(
      [...SETTINGS_QUERY_KEYS.personal(), backendId, orgId],
      {},
    );
    return { client, conversation };
  }

  function renderWithWorkspaceProvider(
    message: string,
    {
      conversationId = "conv-1",
      files = ["report.html", "out/bundle.zip"],
      isCloud = false,
    }: {
      conversationId?: string;
      files?: string[];
      isCloud?: boolean;
    } = {},
  ) {
    mockConversationId = conversationId;
    if (isCloud) {
      setRegisteredBackends([
        {
          id: "cloud-test",
          name: "Cloud Test",
          kind: "cloud",
          host: "https://app.all-hands.dev",
          apiKey: "cloud-secret-key",
        },
      ]);
      setActiveSelection({ backendId: "cloud-test", orgId: "org-1" });
      listCloudConversationFilesMock.mockResolvedValue(files);
    } else {
      setRegisteredBackends([
        {
          id: "local-test",
          name: "Local Test",
          kind: "local",
          host: "http://localhost:8000",
          apiKey: "local-secret-key",
        },
      ]);
      setActiveSelection({ backendId: "local-test", orgId: null });
      server.use(
        http.post("http://localhost:8000/api/bash/execute_bash_command", () =>
          HttpResponse.json({
            exit_code: 0,
            stdout: files.map((file) => `./${file}`).join("\n"),
            stderr: "",
          }),
        ),
        http.post(
          "http://localhost:8000/api/conversations/:id/bash/execute_bash_command",
          () =>
            HttpResponse.json({
              exit_code: 0,
              stdout: files.map((file) => `./${file}`).join("\n"),
              stderr: "",
            }),
        ),
      );
    }

    const { client } = makeQueryClient(
      conversationId,
      isCloud ? "cloud-test" : "local-test",
      isCloud ? "org-1" : null,
    );
    if (isCloud) {
      client.setQueryData(
        ["workspace-files", "cloud", conversationId, "/workspace/project"],
        files,
      );
    }

    return render(
      <QueryClientProvider client={client}>
        <ActiveBackendProvider>
          <WorkspaceFilesForChatProvider>
            <ChatMessage type="agent" message={message} />
          </WorkspaceFilesForChatProvider>
        </ActiveBackendProvider>
      </QueryClientProvider>,
    );
  }

  beforeEach(() => {
    mockConversationId = "conv-1";
    openWorkspaceFile.mockClear();
    readCloudConversationFileMock.mockReset();
    listCloudConversationFilesMock.mockReset();
    vi.mocked(displayErrorToast).mockClear();
    vi.mocked(downloadBlob).mockClear();
    ConversationService.setCurrentConversation(null);
  });

  afterEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    __resetActiveStoreForTests();
  });

  it("shows Open and Download actions for existing HTML and ZIP deliverables and downloads exact bytes without credentials in the URL", async () => {
    const htmlBytes = new TextEncoder().encode("<h1>Report v1</h1>\n");
    const zipBytes = new Uint8Array([
      0x50, 0x4b, 0x03, 0x04, 0x00, 0x14, 0x00, 0x08,
    ]);
    const requestedUrls: string[] = [];
    let sessionRequests = 0;

    server.use(
      http.post("http://localhost:8000/api/auth/workspace-session", () => {
        sessionRequests += 1;
        return HttpResponse.json({ ok: true });
      }),
      http.get(
        "http://localhost:8000/api/conversations/:conversationId/workspace/*",
        ({ request, params }) => {
          requestedUrls.push(request.url);
          if (params.conversationId !== "conv-1") {
            return new HttpResponse(null, { status: 404 });
          }
          if (request.url.endsWith("/report.html")) {
            return new HttpResponse(htmlBytes, {
              status: 200,
              headers: { "Content-Type": "text/html" },
            });
          }
          if (request.url.endsWith("/out/bundle.zip")) {
            return new HttpResponse(zipBytes, {
              status: 200,
              headers: { "Content-Type": "application/zip" },
            });
          }
          return new HttpResponse(null, { status: 404 });
        },
      ),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider(
      "Created `report.html`, `out/bundle.zip`, and ignored `missing.zip`.",
    );

    const downloadButtons = await screen.findAllByTestId(
      "markdown-file-path-download",
    );
    expect(downloadButtons).toHaveLength(2);
    expect(screen.getAllByTestId("markdown-file-path-link")).toHaveLength(2);
    expect(screen.getByText("missing.zip").tagName).toBe("CODE");

    await user.click(downloadButtons[0]);
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(1));
    const [htmlBlob, htmlFilename] = vi.mocked(downloadBlob).mock.calls[0];
    expect(htmlFilename).toBe("report.html");
    expect(Array.from(new Uint8Array(await htmlBlob.arrayBuffer()))).toEqual(
      Array.from(htmlBytes),
    );

    await user.click(downloadButtons[1]);
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(2));
    const [zipBlob, zipFilename] = vi.mocked(downloadBlob).mock.calls[1];
    expect(zipFilename).toBe("bundle.zip");
    expect(Array.from(new Uint8Array(await zipBlob.arrayBuffer()))).toEqual(
      Array.from(zipBytes),
    );

    expect(sessionRequests).toBe(1);
    expect(requestedUrls).toEqual([
      "http://localhost:8000/api/conversations/conv-1/workspace/report.html",
      "http://localhost:8000/api/conversations/conv-1/workspace/out/bundle.zip",
    ]);
    for (const url of requestedUrls) {
      expect(url).not.toContain("secret-session-token");
      expect(url).not.toContain("local-secret-key");
    }
  });

  it("fetches updated bytes after a file is rewritten rather than serving a stale cached body", async () => {
    let body = "<h1>Version 1</h1>";

    server.use(
      http.post("http://localhost:8000/api/auth/workspace-session", () =>
        HttpResponse.json({ ok: true }),
      ),
      http.get(
        "http://localhost:8000/api/conversations/conv-1/workspace/report.html",
        () =>
          new HttpResponse(body, {
            status: 200,
            headers: { "Content-Type": "text/html" },
          }),
      ),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider("Generated `report.html`.", {
      files: ["report.html"],
    });

    const downloadBtn = await screen.findByTestId(
      "markdown-file-path-download",
    );

    await user.click(downloadBtn);
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(1));
    await expect(vi.mocked(downloadBlob).mock.calls[0][0].text()).resolves.toBe(
      "<h1>Version 1</h1>",
    );

    // Agent rewrites the file
    body = "<h1>Version 2</h1>";

    await user.click(downloadBtn);
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(2));
    await expect(vi.mocked(downloadBlob).mock.calls[1][0].text()).resolves.toBe(
      "<h1>Version 2</h1>",
    );
  });

  it("scopes downloads to the reply's conversation even when ConversationService holds a different conversation", async () => {
    const requestedUrls: string[] = [];
    ConversationService.setCurrentConversation({
      id: "conv-other",
      conversation_url: "http://localhost:8000/api/conversations/conv-other",
      session_api_key: "other-key",
      workspace: { working_dir: "/workspace/other" },
    } as never);

    server.use(
      http.post("http://localhost:8000/api/auth/workspace-session", () =>
        HttpResponse.json({ ok: true }),
      ),
      http.get(
        "http://localhost:8000/api/conversations/:conversationId/workspace/*",
        ({ request }) => {
          requestedUrls.push(request.url);
          return new HttpResponse("from conv-1", { status: 200 });
        },
      ),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider("See `report.html`.", {
      conversationId: "conv-1",
      files: ["report.html"],
    });

    await user.click(await screen.findByTestId("markdown-file-path-download"));
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(1));
    expect(requestedUrls).toEqual([
      "http://localhost:8000/api/conversations/conv-1/workspace/report.html",
    ]);
  });

  it("reports file-not-found distinctly from access-denied and never saves a file on failure", async () => {
    let responseStatus = 404;

    server.use(
      http.post("http://localhost:8000/api/auth/workspace-session", () =>
        HttpResponse.json({ ok: true }),
      ),
      http.get(
        "http://localhost:8000/api/conversations/conv-1/workspace/report.html",
        () => new HttpResponse(null, { status: responseStatus }),
      ),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider("See `report.html`.", {
      files: ["report.html"],
    });

    const downloadBtn = await screen.findByTestId(
      "markdown-file-path-download",
    );

    // 404 Not Found
    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith("FILES$NOT_FOUND_ERROR"),
    );
    expect(downloadBlob).not.toHaveBeenCalled();

    // 403 Access Denied
    vi.mocked(displayErrorToast).mockClear();
    responseStatus = 403;
    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "FILES$ACCESS_DENIED_ERROR",
      ),
    );
    expect(downloadBlob).not.toHaveBeenCalled();

    // 401 Access Denied
    vi.mocked(displayErrorToast).mockClear();
    responseStatus = 401;
    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "FILES$ACCESS_DENIED_ERROR",
      ),
    );
    expect(downloadBlob).not.toHaveBeenCalled();
  });

  it("downloads text files via the Cloud endpoint and withholds binary downloads on Cloud (OHE-3631)", async () => {
    readCloudConversationFileMock.mockResolvedValue("<h1>Cloud HTML</h1>");

    const user = userEvent.setup();
    renderWithWorkspaceProvider(
      "Generated `report.html` and `out/bundle.zip`.",
      {
        files: ["report.html", "out/bundle.zip"],
        isCloud: true,
      },
    );

    // Both HTML and ZIP render Open links, but only HTML offers Download on Cloud
    const openLinks = await screen.findAllByTestId("markdown-file-path-link");
    expect(openLinks).toHaveLength(2);
    const downloadButtons = screen.getAllByTestId(
      "markdown-file-path-download",
    );
    expect(downloadButtons).toHaveLength(1);

    await user.click(downloadButtons[0]);
    await waitFor(() => expect(downloadBlob).toHaveBeenCalledTimes(1));
    expect(readCloudConversationFileMock).toHaveBeenCalledWith(
      "conv-1",
      "/workspace/project/report.html",
    );
    const [blob, filename] = vi.mocked(downloadBlob).mock.calls[0];
    expect(filename).toBe("report.html");
    await expect(blob.text()).resolves.toBe("<h1>Cloud HTML</h1>");
  });

  it("distinguishes 404 vs 403 errors from the Cloud conversation-file endpoint and refuses corrupt binary downloads", async () => {
    readCloudConversationFileMock.mockRejectedValueOnce(
      new HttpError(404, "Not Found"),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider("See `report.html`.", {
      files: ["report.html"],
      isCloud: true,
    });

    const downloadBtn = await screen.findByTestId(
      "markdown-file-path-download",
    );

    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith("FILES$NOT_FOUND_ERROR"),
    );

    vi.mocked(displayErrorToast).mockClear();
    readCloudConversationFileMock.mockRejectedValueOnce(
      new HttpError(403, "Forbidden"),
    );
    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "FILES$ACCESS_DENIED_ERROR",
      ),
    );
    expect(downloadBlob).not.toHaveBeenCalled();

    // Even if a non-binary extension contains NUL bytes, refuse to save a corrupt file
    vi.mocked(displayErrorToast).mockClear();
    readCloudConversationFileMock.mockResolvedValueOnce("PK\u0003\u0004\u0000");
    await user.click(downloadBtn);
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "FILES$CLOUD_BINARY_DOWNLOAD_UNSUPPORTED",
      ),
    );
    expect(downloadBlob).not.toHaveBeenCalled();
  });

  it("reports access-denied when minting the local workspace session returns 401", async () => {
    server.use(
      http.post(
        "http://localhost:8000/api/auth/workspace-session",
        () => new HttpResponse(null, { status: 401 }),
      ),
    );

    const user = userEvent.setup();
    renderWithWorkspaceProvider("See `report.html`.", {
      files: ["report.html"],
    });

    await user.click(await screen.findByTestId("markdown-file-path-download"));
    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "FILES$ACCESS_DENIED_ERROR",
      ),
    );
    expect(downloadBlob).not.toHaveBeenCalled();
  });
});
