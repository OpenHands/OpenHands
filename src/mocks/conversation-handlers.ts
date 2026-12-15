import { http, delay, HttpResponse, passthrough } from "msw";
import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import type { DirectConversationInfo } from "#/api/agent-server-adapter";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import type { SharedConversation } from "@openhands/typescript-client";
import {
  ExecutionStatus,
  type OpenHandsEvent,
} from "#/types/agent-server/core";
import {
  TABLE_DEMO_CONVERSATION_ID,
  TABLE_DEMO_EVENTS,
} from "#/fixtures/table-demo-conversation";
import {
  CANVAS_DEMO_CONVERSATION_ID,
  CANVAS_DEMO_EVENTS,
  CANVAS_DEMO_FILE_PATH,
  CANVAS_DEMO_MARKDOWN,
} from "#/fixtures/canvas-demo-conversation";

/** Map from conversation id → events returned by GET /events/search */
const CONVERSATION_EVENTS: Record<string, unknown[]> = {
  [TABLE_DEMO_CONVERSATION_ID]: TABLE_DEMO_EVENTS,
  [CANVAS_DEMO_CONVERSATION_ID]: CANVAS_DEMO_EVENTS,
};

/**
 * Mock content search is opt-in: `npm run dev:mock` should mirror a backend
 * without the local-only content-search feature by default. Flip to true to
 * demo the search UI against the fixture conversations.
 */
export const MOCK_CONTENT_SEARCH_ENABLED = false;

const now = Date.now();
const PAGINATION_LOCAL_CONVERSATION_ID = "pagination-local";
const PAGINATION_CLOUD_CONVERSATION_ID = "pagination-cloud";
const PAGINATION_EVENT_COUNT = 100;
const PAGINATION_PAGE_DELAY_MS = 500;
const MOBILE_SAFE_AREA_SHARED_CONVERSATION_ID = "mobile-safe-area";
const MOBILE_SAFE_AREA_SHARED_CONVERSATION: SharedConversation = {
  id: MOBILE_SAFE_AREA_SHARED_CONVERSATION_ID,
  created_by_user_id: null,
  selected_repository: null,
  selected_branch: null,
  git_provider: null,
  title: "Shared mobile conversation",
  pr_number: [],
  llm_model: null,
  metrics: null,
  parent_conversation_id: null,
  sub_conversation_ids: [],
  created_at: "2026-11-01T12:00:00.000Z",
  updated_at: "2026-11-01T12:00:00.000Z",
};

const PAGINATION_BASE_TIME = Date.UTC(2026, 4, 13, 0, 0, 0);

type MockConversation = DirectConversationInfo & {
  selected_repository?: string | null;
  selected_branch?: string | null;
  git_provider?: string | null;
};

type CloudProxyEnvelope = {
  method?: string;
  path?: string;
};

const conversations: MockConversation[] = [
  {
    id: "1",
    title: "My New Project",
    created_at: new Date(now).toISOString(),
    updated_at: new Date(now).toISOString(),
    execution_status: "waiting_for_confirmation",
    // User-authored tags so the layouts menu's Tag Filters section and the
    // card chips have something to show in mock mode.
    tags: { project: "vault", work: "" },
  },
  {
    id: "2",
    title: "Repo Testing",
    created_at: new Date(now - 2 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 2 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    selected_repository: "octocat/hello-world",
    git_provider: "github",
  },
  {
    id: "3",
    title: "Another Project",
    created_at: new Date(now - 5 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 5 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    selected_repository: "octocat/earth",
    selected_branch: "main",
  },
  // Conversation whose sandbox has been removed (MISSING). The conversation
  // history is still readable but the sandbox cannot be resumed — the chat
  // input is replaced with a read-only archived banner.
  {
    id: "4",
    title: "Archived Project",
    created_at: new Date(now - 10 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 10 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    sandbox_status: "MISSING",
  },
  // Conversation whose sandbox encountered an unrecoverable error. Same
  // read-only treatment but with the "Sandbox error" variant of the banner.
  {
    id: "5",
    title: "Errored Project",
    created_at: new Date(now - 7 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 7 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    sandbox_status: "ERROR",
  },
  {
    id: PAGINATION_LOCAL_CONVERSATION_ID,
    title: "Local pagination fixture",
    created_at: new Date(now - 6 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 6 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    workspace: { working_dir: "/workspace/project" },
  },
  {
    id: TABLE_DEMO_CONVERSATION_ID,
    title: "Wide table demo",
    created_at: new Date(now - 1 * 24 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 1 * 24 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    workspace: { working_dir: "/workspace/project" },
  },
  {
    id: CANVAS_DEMO_CONVERSATION_ID,
    title: "Generated canvas demo",
    created_at: new Date(now - 12 * 60 * 60 * 1000).toISOString(),
    updated_at: new Date(now - 12 * 60 * 60 * 1000).toISOString(),
    execution_status: "idle",
    workspace: { working_dir: "/workspace/project" },
  },
];

const CONVERSATIONS = new Map<string, MockConversation>(
  conversations.map((conversation) => [conversation.id, conversation]),
);

const MODEL_ROUTER_ROUTES = new Map<
  string,
  Array<{ name: string; profile_name?: string }>
>();

const paginationEventsByConversation = new Map<string, OpenHandsEvent[]>([
  [
    PAGINATION_LOCAL_CONVERSATION_ID,
    createPaginationEvents("Local pagination message"),
  ],
  [
    PAGINATION_CLOUD_CONVERSATION_ID,
    createPaginationEvents("Cloud pagination message"),
  ],
]);

function createPaginationEvent(
  index: number,
  messagePrefix: string,
): OpenHandsEvent {
  return {
    id: `${messagePrefix.toLowerCase().replaceAll(" ", "-")}-${index}`,
    // Split an equal-timestamp pair across the 50-event initial page.
    timestamp: new Date(
      PAGINATION_BASE_TIME + (index === 51 ? 50 : index) * 60_000,
    ).toISOString(),
    source: "agent",
    llm_message: {
      role: "assistant",
      content: [{ type: "text", text: `${messagePrefix} ${index}` }],
    },
    activated_skills: [],
    extended_content: [],
  };
}

function createPaginationEvents(messagePrefix: string): OpenHandsEvent[] {
  return Array.from({ length: PAGINATION_EVENT_COUNT }, (_, index) =>
    createPaginationEvent(index + 1, messagePrefix),
  );
}

function searchPaginationEvents(
  events: OpenHandsEvent[],
  searchParams: URLSearchParams,
) {
  const limit = Number(searchParams.get("limit") ?? "100");
  const timestampLt = searchParams.get("timestamp__lt");
  const sortOrder = searchParams.get("sort_order");
  const filtered = timestampLt
    ? events.filter((event) => (event.timestamp ?? "") < timestampLt)
    : events;
  const sorted = [...filtered].sort((a, b) =>
    (a.timestamp ?? "").localeCompare(b.timestamp ?? ""),
  );
  // Agent Server walks the ordered log backwards, including timestamp ties.
  if (sortOrder === "TIMESTAMP_DESC") sorted.reverse();

  const pageId = searchParams.get("page_id");
  const start = pageId
    ? Math.max(
        0,
        sorted.findIndex((event) => event.id === pageId),
      )
    : 0;
  return {
    items: sorted.slice(start, start + limit),
    next_page_id: sorted[start + limit]?.id ?? null,
  };
}

async function maybeReturnPaginationEvents(
  conversationId: string,
  searchParams: URLSearchParams,
) {
  const events = paginationEventsByConversation.get(conversationId);
  if (!events) return null;
  if (searchParams.has("timestamp__lt") || searchParams.has("page_id")) {
    await delay(PAGINATION_PAGE_DELAY_MS);
  }
  return searchPaginationEvents(events, searchParams);
}

function createCloudPaginationConversation(): AppConversation {
  const createdAt = new Date(now - 6 * 24 * 60 * 60 * 1000).toISOString();
  const updatedAt = createdAt;

  return {
    id: PAGINATION_CLOUD_CONVERSATION_ID,
    created_by_user_id: null,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    title: "Cloud pagination fixture",
    trigger: null,
    pr_number: [],
    llm_model: "openhands/claude-haiku-4-5-20251001",
    metrics: null,
    created_at: createdAt,
    updated_at: updatedAt,
    execution_status: ExecutionStatus.IDLE,
    conversation_url: null,
    session_api_key: null,
    sandbox_id: null,
    workspace: { working_dir: "/workspace/project" },
    public: false,
    sub_conversation_ids: [],
  };
}

const CLOUD_PAGINATION_CONVERSATION = createCloudPaginationConversation();

function createConversationResponse(
  conversation: MockConversation,
): DirectConversationInfo {
  return {
    id: conversation.id,
    title: conversation.title ?? null,
    created_at: conversation.created_at,
    updated_at: conversation.updated_at,
    execution_status: conversation.execution_status ?? "idle",
    sandbox_status: conversation.sandbox_status ?? null,
    metrics: conversation.metrics ?? null,
    agent: conversation.agent ?? null,
    workspace: conversation.workspace ?? null,
    tags: conversation.tags ?? null,
  };
}

function listConversationResponses(ids?: string[] | null) {
  if (!ids || ids.length === 0) {
    return Array.from(CONVERSATIONS.values()).map(createConversationResponse);
  }

  return ids.map((id) => {
    const conversation = CONVERSATIONS.get(id);
    return conversation ? createConversationResponse(conversation) : null;
  });
}

export const CONVERSATION_HANDLERS = [
  http.get("*/api/shared-conversations", ({ request }) => {
    const searchParams = new URL(request.url).searchParams;
    const ids =
      searchParams.getAll("ids[]").length > 0
        ? searchParams.getAll("ids[]")
        : searchParams.getAll("ids");
    return HttpResponse.json(
      ids.map((id) =>
        id === MOBILE_SAFE_AREA_SHARED_CONVERSATION_ID
          ? MOBILE_SAFE_AREA_SHARED_CONVERSATION
          : null,
      ),
    );
  }),

  http.get("*/api/shared-events/search", () =>
    HttpResponse.json({ items: [], next_page_id: null }),
  ),

  http.get("*/api/conversations/search", async ({ request }) => {
    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit") ?? "20");
    const items = Array.from(CONVERSATIONS.values())
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
      .slice(0, limit)
      .map(createConversationResponse);

    return HttpResponse.json({ items, next_page_id: null });
  }),

  // Content search (local-only backend feature, disabled in mock mode by
  // default so the conversation panel matches a backend without the feature).
  http.get("*/api/conversations/search/enabled", () => {
    if (!MOCK_CONTENT_SEARCH_ENABLED) {
      return passthrough();
    }
    return HttpResponse.json({ enabled: true });
  }),
  http.get("*/api/conversations/search-content", async ({ request }) => {
    if (!MOCK_CONTENT_SEARCH_ENABLED) {
      return passthrough();
    }
    const url = new URL(request.url);
    const query = (url.searchParams.get("query") ?? "").toLowerCase();
    const limit = Number(url.searchParams.get("limit") ?? "50");
    const hits = Array.from(CONVERSATIONS.values())
      .flatMap((conversation) => {
        const title = conversation.title ?? "";
        const matchInTitle = title.toLowerCase().includes(query);
        const titleHits = matchInTitle
          ? [
              {
                conversation_id: conversation.id,
                title,
                event_id: `${conversation.id}:__title__`,
                source: "title",
                timestamp: null as string | null,
                snippet: title,
              },
            ]
          : [];
        const eventHits = (CONVERSATION_EVENTS[conversation.id] ?? [])
          .map((event, index) => {
            const openHandsEvent = event as {
              _type?: string;
              message?: string;
            };
            const text = openHandsEvent.message ?? "";
            if (!query || !text.toLowerCase().includes(query)) return null;
            const at = text.toLowerCase().indexOf(query);
            const from = Math.max(0, at - 30);
            const snippet = `[${text.slice(from, at + query.length)}]${text.slice(
              at + query.length,
              at + query.length + 40,
            )}`;
            return {
              conversation_id: conversation.id,
              title,
              event_id: `event-${index}`,
              source: openHandsEvent._type === "action" ? "assistant" : "user",
              timestamp: conversation.updated_at,
              snippet,
            };
          })
          .filter((hit): hit is NonNullable<typeof hit> => hit !== null);
        return [...titleHits, ...eventHits];
      })
      .slice(0, limit);
    const capped = hits.length === limit;
    return HttpResponse.json({
      results: hits,
      total: hits.length,
      capped,
    });
  }),

  http.get("*/api/conversations", async ({ request }) => {
    const url = new URL(request.url);
    // Axios serializes arrays as `ids[]=a&ids[]=b` (bracket notation).
    // Fall back to plain `ids` to support both formats.
    const ids =
      url.searchParams.getAll("ids[]").length > 0
        ? url.searchParams.getAll("ids[]")
        : url.searchParams.getAll("ids");
    return HttpResponse.json(listConversationResponses(ids));
  }),

  http.get("*/api/conversations/:conversationId", async ({ params }) => {
    const conversationId = params.conversationId as string;
    const conversation = CONVERSATIONS.get(conversationId);
    if (conversation) {
      return HttpResponse.json(createConversationResponse(conversation));
    }
    return HttpResponse.json(null, { status: 404 });
  }),

  http.post("*/api/conversations", async () => {
    await delay();
    const conversation: MockConversation = {
      id: `${Math.floor(Math.random() * 100000)}`,
      title: "New Conversation",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      execution_status: "idle",
    };
    CONVERSATIONS.set(conversation.id, conversation);
    return HttpResponse.json(createConversationResponse(conversation), {
      status: 201,
    });
  }),

  http.patch(
    "/api/conversations/:conversationId",
    async ({ params, request }) => {
      const conversationId = params.conversationId as string;
      const conversation = CONVERSATIONS.get(conversationId);

      if (conversation) {
        const body = (await request.json()) as {
          title?: string;
          tags?: Record<string, string>;
        } | null;
        // PATCH replaces the complete tags map (agent-server semantics);
        // title-only and tags-only patches both persist.
        if (body?.title || body?.tags) {
          CONVERSATIONS.set(conversationId, {
            ...conversation,
            ...(body.title ? { title: body.title } : {}),
            ...(body.tags ? { tags: body.tags } : {}),
            updated_at: new Date().toISOString(),
          });
          return HttpResponse.json(null, { status: 200 });
        }
      }
      return HttpResponse.json(null, { status: 404 });
    },
  ),

  http.delete("*/api/conversations/:conversationId", async ({ params }) => {
    const conversationId = params.conversationId as string;
    if (CONVERSATIONS.has(conversationId)) {
      CONVERSATIONS.delete(conversationId);
      return HttpResponse.json(null, { status: 200 });
    }
    return HttpResponse.json(null, { status: 404 });
  }),

  http.get("*/api/conversations/:conversationId/events/count", async () =>
    HttpResponse.json(0),
  ),

  http.get(
    "*/api/conversations/:conversationId/events/search",
    async ({ params, request }) => {
      const conversationId = params.conversationId as string;
      const searchParams = new URL(request.url).searchParams;
      const paginationPage = await maybeReturnPaginationEvents(
        conversationId,
        searchParams,
      );
      if (paginationPage) return HttpResponse.json(paginationPage);

      const staticEvents = CONVERSATION_EVENTS[conversationId];
      if (staticEvents) {
        return HttpResponse.json(
          searchPaginationEvents(
            staticEvents as OpenHandsEvent[],
            searchParams,
          ),
        );
      }

      return HttpResponse.json({ items: [], next_page_id: null });
    },
  ),

  http.post("*/api/conversations/:conversationId/events", async () =>
    HttpResponse.json({ ok: true }),
  ),

  http.post(
    "*/api/conversations/:conversationId/secrets",
    async ({ params, request }) => {
      if (!CONVERSATIONS.has(params.conversationId as string)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      const body = (await request.json()) as {
        secrets?: Record<string, string>;
      };
      if (!body.secrets || Object.keys(body.secrets).length === 0) {
        return HttpResponse.json(
          { detail: "Secret required" },
          { status: 400 },
        );
      }
      return HttpResponse.json({ success: true });
    },
  ),

  http.post(
    "*/api/conversations/:conversationId/mcp",
    async ({ params, request }) => {
      if (!CONVERSATIONS.has(params.conversationId as string)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      const body = (await request.json()) as {
        mcp_servers?: Record<string, unknown>;
      };
      if (!body.mcp_servers || Object.keys(body.mcp_servers).length === 0) {
        return HttpResponse.json(
          { detail: "MCP server required" },
          { status: 400 },
        );
      }
      return HttpResponse.json({ success: true });
    },
  ),

  http.post(
    "*/api/conversations/:conversationId/switch_llm",
    async ({ params }) => {
      if (!CONVERSATIONS.has(params.conversationId as string)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      return HttpResponse.json({ success: true });
    },
  ),

  http.post(
    "*/api/conversations/:conversationId/switch_reasoning_effort",
    async ({ params }) => {
      if (!CONVERSATIONS.has(params.conversationId as string)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      return HttpResponse.json({ success: true });
    },
  ),

  http.get(
    "*/api/conversations/:conversationId/model_router",
    async ({ params }) => {
      const conversationId = params.conversationId as string;
      if (!CONVERSATIONS.has(conversationId)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      return HttpResponse.json({
        enabled: true,
        routes: MODEL_ROUTER_ROUTES.get(conversationId) ?? [],
      });
    },
  ),

  http.post(
    "*/api/conversations/:conversationId/model_router/routes",
    async ({ params, request }) => {
      const conversationId = params.conversationId as string;
      if (!CONVERSATIONS.has(conversationId)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      const body = (await request.json()) as {
        profile_name?: string;
        route_name?: string | null;
      };
      const routeName = body.route_name || body.profile_name;
      if (!body.profile_name || !routeName) {
        return HttpResponse.json(
          { detail: "Profile name required" },
          { status: 400 },
        );
      }
      const routes = MODEL_ROUTER_ROUTES.get(conversationId) ?? [];
      if (routes.some((route) => route.name === routeName)) {
        return HttpResponse.json(
          { detail: "Conversation cannot add this model router route" },
          { status: 400 },
        );
      }
      const nextRoutes = [
        ...routes,
        { name: routeName, profile_name: body.profile_name },
      ];
      MODEL_ROUTER_ROUTES.set(conversationId, nextRoutes);
      return HttpResponse.json({
        enabled: true,
        routes: nextRoutes,
      });
    },
  ),

  http.patch(
    "*/api/conversations/:conversationId/model_router",
    async ({ params, request }) => {
      const conversationId = params.conversationId as string;
      if (!CONVERSATIONS.has(conversationId)) {
        return HttpResponse.json(
          { detail: "Conversation not found" },
          { status: 404 },
        );
      }
      const body = (await request.json()) as {
        selection?: { manual_route_name?: string | null; mode?: string };
      };
      return HttpResponse.json({
        enabled: true,
        routes: MODEL_ROUTER_ROUTES.get(conversationId) ?? [],
        selection: body.selection ?? { mode: "auto" },
      });
    },
  ),

  // The generated-canvas fixture behaves like a real workspace artifact:
  // after the chat chip opens the Files drawer, its static-session URL serves
  // the same Markdown bytes carried by the file-editor observation.
  http.get(
    "*/api/conversations/:conversationId/workspace/*",
    ({ params, request }) => {
      const conversationId = params.conversationId?.toString();
      const url = new URL(request.url);
      if (
        conversationId === CANVAS_DEMO_CONVERSATION_ID &&
        url.pathname.endsWith(`/${CANVAS_DEMO_FILE_PATH}`)
      ) {
        return HttpResponse.text(CANVAS_DEMO_MARKDOWN, {
          headers: { "Content-Type": "text/markdown; charset=utf-8" },
        });
      }
      // Leave every other workspace-file GET on its previous bypass behavior
      // so this fixture handler does not force 404s for unrelated mocks.
      return passthrough();
    },
  ),

  http.post("*/api/conversations/:conversationId/pause", async () =>
    HttpResponse.json({ success: true }),
  ),

  http.post("*/api/conversations/:conversationId/interrupt", async () =>
    HttpResponse.json({ success: true }),
  ),

  http.post("*/api/conversations/:conversationId/run", async () =>
    HttpResponse.json({ success: true }),
  ),

  http.post("*/api/cloud-proxy", async ({ request }) => {
    const envelope = (await request.json()) as CloudProxyEnvelope;
    const upstreamPath = envelope.path ?? "/";
    const upstreamUrl = new URL(upstreamPath, "https://mock-cloud.test");

    if (upstreamUrl.pathname === "/api/v1/app-conversations") {
      const ids = upstreamUrl.searchParams.getAll("ids");
      if (ids.length > 0) {
        return HttpResponse.json(
          ids.map((id) =>
            id === PAGINATION_CLOUD_CONVERSATION_ID
              ? CLOUD_PAGINATION_CONVERSATION
              : null,
          ),
        );
      }
    }

    if (upstreamUrl.pathname === "/api/v1/app-conversations/search") {
      return HttpResponse.json({
        items: [CLOUD_PAGINATION_CONVERSATION],
        next_page_id: null,
      });
    }

    if (
      upstreamUrl.pathname ===
      `/api/v1/conversation/${PAGINATION_CLOUD_CONVERSATION_ID}/events/search`
    ) {
      const paginationPage = await maybeReturnPaginationEvents(
        PAGINATION_CLOUD_CONVERSATION_ID,
        upstreamUrl.searchParams,
      );
      return HttpResponse.json(paginationPage);
    }

    if (upstreamUrl.pathname === "/api/v1/settings") {
      return HttpResponse.json({
        llm_model: "openhands/claude-haiku-4-5-20251001",
        llm_base_url: "",
        llm_api_key: null,
        llm_api_key_set: false,
        search_api_key_set: false,
        agent: "CodeActAgent",
        language: "en",
        user_consents_to_analytics: false,
        provider_tokens_set: { github: "" },
      });
    }

    if (upstreamUrl.pathname === "/api/keys/current") {
      return HttpResponse.json({
        id: "mock-key",
        name: "Mock key",
        org_id: "org-1",
        user_id: "user-1",
        auth_type: "api_key",
      });
    }

    if (upstreamUrl.pathname === "/api/organizations") {
      return HttpResponse.json({
        items: [{ id: "org-1", name: "Mock Org", is_personal: true }],
        current_org_id: "org-1",
      });
    }

    if (upstreamUrl.pathname === "/api/organizations/org-1/me") {
      return HttpResponse.json({ org_id: "org-1", user_id: "org-1" });
    }

    if (upstreamUrl.pathname === "/api/authenticate") {
      return HttpResponse.json({ ok: true });
    }

    return HttpResponse.json({});
  }),

  http.post("*/api/conversations/:conversationId/ask_agent", async () =>
    HttpResponse.json({ response: "Mock agent response" }),
  ),

  http.get("*/api/vscode/url", async () => HttpResponse.json({ url: null })),

  http.post("*/api/skills", async () => HttpResponse.json({ skills: [] })),

  http.get("*/api/skills/catalog", async () =>
    HttpResponse.json({
      skills: SKILLS_CATALOG.map((entry) => ({
        name: entry.name,
        type: "knowledge",
        content: entry.content,
        triggers: entry.triggers ?? [],
        source: null,
        description: entry.description,
        origin: "public",
      })),
    }),
  ),

  http.post(
    "/api/v1/conversations/:conversationId/pending-messages",
    async () => HttpResponse.json({ id: "mock-pending-id", position: 0 }),
  ),
];
