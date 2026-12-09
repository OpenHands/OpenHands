import type { QueryClient } from "@tanstack/react-query";
import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  getACPToolCallTitleKey,
  stripRedundantTitlePrefix,
} from "#/components/conversation-events/chat/event-content-helpers/get-acp-tool-call-content";
import { getActionEventTitleDescriptor } from "#/components/conversation-events/chat/event-content-helpers/get-action-event-title";
import { parseMessageFromEvent } from "#/components/conversation-events/chat/event-content-helpers/parse-message-from-event";
import { shouldRenderEvent } from "#/components/conversation-events/chat/event-content-helpers/should-render-event";
import { splitInlineThink } from "#/components/conversation-events/chat/event-thought-helpers";
import { conversationHistoryQueryOptions } from "#/hooks/query/conversation-history-query-options";
import i18n, { OPENHANDS_I18N_NAMESPACE } from "#/i18n";
import type {
  CanvasExtensionConversationItem,
  CanvasExtensionConversationStatus,
  CanvasExtensionDispose,
} from "#/types/canvas-extension";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import type { ACPToolCallEvent } from "#/types/agent-server/core/events/acp-tool-call-event";
import { asSessionFrame } from "#/types/agent-server/session-frames";
import {
  isACPToolCallEvent,
  isActionEvent,
  isAgentServerEvent,
  isConversationStateUpdateEvent,
  isMessageEvent,
} from "#/types/agent-server/type-guards";
import {
  isMissingSandboxStatus,
  isRuntimeUnavailableSandboxStatus,
} from "#/utils/conversation-archive-status";
import { createSeqCursor } from "#/utils/session-seq-cursor";
import {
  reportedExecutionStatus,
  trackReplayStatus,
} from "#/utils/session-replay-status";
import { sendWebSocketAuth } from "#/utils/websocket-auth";
import { startHandshakeWatchdog } from "#/utils/websocket-handshake";
import { buildWebSocketUrl } from "#/utils/websocket-url";

// Reconnect backoff, as the chat's socket: 1s, 2s, 4s, ... capped at 30s.
const RECONNECT_BASE_DELAY_MS = 1_000;
const RECONNECT_MAX_DELAY_MS = 30_000;
/** How often a conversation with no runtime to connect to is checked again. */
const RUNTIME_POLL_MS = 5_000;

const FILE_EDIT_COMMANDS = new Set([
  "create",
  "str_replace",
  "insert",
  "undo_edit",
]);

/** Maps an absolute path from an action to a workspace-relative one, or null. */
export type ToWorkspacePath = (path: string) => string | null;

export function toConversationStatus(
  executionStatus: ExecutionStatus | null | undefined,
): CanvasExtensionConversationStatus {
  switch (executionStatus) {
    case ExecutionStatus.RUNNING:
      return "running";
    case ExecutionStatus.ERROR:
    case ExecutionStatus.STUCK:
      return "error";
    default:
      return "idle";
  }
}

/** The status a conversation's REST record reports. */
export function getConversationStatus(
  conversation: AppConversation,
): CanvasExtensionConversationStatus {
  if (isMissingSandboxStatus(conversation.sandbox_status)) return "deleted";
  if (isRuntimeUnavailableSandboxStatus(conversation.sandbox_status)) {
    return "error";
  }
  if (conversation.sandbox_status === "STARTING") return "starting";
  if (conversation.sandbox_status === "PAUSED") return "paused";
  if (!conversation.conversation_url) return "starting";
  return toConversationStatus(conversation.execution_status);
}

/** Whether the chat would open its socket for this conversation. */
function hasLiveRuntime(conversation: AppConversation): boolean {
  return (
    !!conversation.conversation_url &&
    conversation.sandbox_status !== "PAUSED" &&
    conversation.sandbox_status !== "STARTING" &&
    !isRuntimeUnavailableSandboxStatus(conversation.sandbox_status)
  );
}

const translatePlain = (key: string, values: Record<string, unknown>) =>
  i18n
    .getFixedT(null, OPENHANDS_I18N_NAMESPACE)(key, values)
    .replace(/<\/?(?:cmd|path)>/g, "");

function getACPEditPaths(
  event: ACPToolCallEvent,
  toWorkspacePath: ToWorkspacePath,
): string[] {
  if (event.tool_kind !== "edit") return [];
  const candidates = (event.content ?? [])
    .filter((block) => block.type === "diff")
    .map((block) => block.path);
  if (candidates.length === 0 && event.raw_input) {
    const input = event.raw_input as Record<string, unknown>;
    candidates.push(input.file_path ?? input.path);
  }
  return [
    ...new Set(
      candidates.flatMap((path) => {
        const relative =
          typeof path === "string" ? toWorkspacePath(path) : null;
        return relative ? [relative] : [];
      }),
    ),
  ];
}

/**
 * The App-facing item for one event, or null for events Apps don't get:
 * observations, system prompts, condensations, tool errors, state updates and
 * anything the chat itself hides.
 */
export function toConversationItem(
  event: OpenHandsEvent,
  toWorkspacePath: ToWorkspacePath,
): CanvasExtensionConversationItem | null {
  if (!shouldRenderEvent(event)) return null;

  if (isMessageEvent(event)) {
    if (event.source !== "user" && event.source !== "agent") return null;
    const parsed = parseMessageFromEvent(event);
    const text =
      event.source === "agent" ? splitInlineThink(parsed).message : parsed;
    if (!text.trim()) return null;
    return {
      type: "message",
      id: event.id,
      role: event.source,
      text,
    };
  }

  if (isActionEvent(event)) {
    // The chat shows a finish action as the agent's reply.
    if (event.action.kind === "FinishAction") {
      const text = event.action.message ?? "";
      return text.trim()
        ? { type: "message", id: event.id, role: "agent", text }
        : null;
    }
    const descriptor = getActionEventTitleDescriptor(event);
    const { action } = event;
    const isFileEdit =
      (action.kind === "FileEditorAction" ||
        action.kind === "StrReplaceEditorAction") &&
      FILE_EDIT_COMMANDS.has(action.command);
    const path =
      isFileEdit && typeof action.path === "string"
        ? toWorkspacePath(action.path)
        : null;
    return {
      type: "step",
      id: event.id,
      summary:
        descriptor.kind === "text"
          ? descriptor.text
          : translatePlain(descriptor.key, descriptor.values),
      paths: path ? [path] : [],
    };
  }

  // An ACP tool call is persisted as a started and a finished event; the
  // finished one is the step, so its diff (and paths) are known.
  if (
    isACPToolCallEvent(event) &&
    event.status !== "pending" &&
    event.status !== "in_progress"
  ) {
    return {
      type: "step",
      id: event.id,
      summary: translatePlain(getACPToolCallTitleKey(event), {
        title: stripRedundantTitlePrefix(event),
      }),
      paths: getACPEditPaths(event, toWorkspacePath),
    };
  }

  return null;
}

export interface WatchConversationOptions {
  conversationId: string;
  listener: (item: CanvasExtensionConversationItem) => void;
  environment: ResolvedActiveBackend;
  /** Throws once the App or its backend is no longer active. */
  assertUsable: () => void;
  /** A client of the App's own: the open chat's cached history stays untouched. */
  historyClient: QueryClient;
  getWorkspacePath: (
    conversation: AppConversation,
    path: string,
  ) => string | null;
}

/**
 * Follows one conversation over the same transport as the chat: the chat's
 * first REST history page (the newest 50 events), then the session socket
 * resumed from the cursor that page returns, reconnecting with backoff.
 */
export function watchConversation({
  conversationId,
  listener,
  environment,
  assertUsable,
  historyClient,
  getWorkspacePath,
}: WatchConversationOptions): CanvasExtensionDispose {
  let closed = false;
  let conversation: AppConversation | null = null;
  let historyDelivered = false;
  let historyAfterSeq: number | null = null;
  let lastStatus: CanvasExtensionConversationStatus | null = null;
  let failures = 0;
  let socket: WebSocket | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const delivered = new Set<string>();
  const cursor = createSeqCursor();
  // Replay bookkeeping, as the chat's socket keeps it.
  let replayThroughSeq: number | null = null;
  let replayStatus: ExecutionStatus | null = null;
  let replayOwnsStatus = false;

  const deliver = (item: CanvasExtensionConversationItem) => {
    if (closed) return;
    try {
      listener(item);
    } catch (error) {
      // One failing call must not stop the items after it.
      console.error("Canvas App conversation listener failed", error);
    }
  };

  const deliverStatus = (status: CanvasExtensionConversationStatus) => {
    if (status === lastStatus) return;
    lastStatus = status;
    deliver({ type: "status", status });
  };

  const deliverEvent = (event: unknown) => {
    if (!isAgentServerEvent(event)) return;
    const current = conversation;
    const item = toConversationItem(event, (path) =>
      current ? getWorkspacePath(current, path) : null,
    );
    if (!item || item.type === "status" || delivered.has(item.id)) return;
    delivered.add(item.id);
    deliver(item);
  };

  const schedule = (delay: number) => {
    if (closed) return;
    timer = setTimeout(() => {
      timer = null;
      void connect();
    }, delay);
  };

  const fail = () => {
    if (closed) return;
    deliverStatus("error");
    failures += 1;
    schedule(
      Math.min(
        RECONNECT_BASE_DELAY_MS * 2 ** (failures - 1),
        RECONNECT_MAX_DELAY_MS,
      ),
    );
  };

  const handleSocketEvent = (
    event: unknown,
    { isReplay, isTransient }: { isReplay: boolean; isTransient: boolean },
  ) => {
    if (!isAgentServerEvent(event)) return;
    if (!isTransient) deliverEvent(event);
    if (isReplay) {
      // The replay's newest status is applied at its boundary; the connect
      // snapshot that follows it is older.
      const replay = trackReplayStatus(event, replayThroughSeq, replayStatus);
      replayStatus = replay.pending;
      if (replay.apply) {
        deliverStatus(toConversationStatus(replay.apply));
        replayOwnsStatus = true;
      }
      return;
    }
    if (!isConversationStateUpdateEvent(event)) return;
    const status = reportedExecutionStatus(event);
    if (!status) return;
    if (isTransient && replayOwnsStatus) {
      replayOwnsStatus = false;
    } else {
      deliverStatus(toConversationStatus(status));
    }
  };

  const openSocket = (live: AppConversation) => {
    // A listener may have disposed the watch while history was delivered.
    if (closed) return;
    const url = buildWebSocketUrl(conversationId, live.conversation_url);
    if (!url) {
      fail();
      return;
    }
    cursor.start(cursor.value ?? historyAfterSeq ?? -1);
    const ws = new WebSocket(
      `${url}?${new URLSearchParams({ after_seq: String(cursor.value) })}`,
    );
    socket = ws;
    let opened = false;
    const cancelWatchdog = startHandshakeWatchdog(ws);
    ws.onopen = () => {
      cancelWatchdog();
      opened = true;
      failures = 0;
      replayThroughSeq = null;
      replayStatus = null;
      replayOwnsStatus = false;
      sendWebSocketAuth(ws, live.session_api_key);
    };
    ws.onmessage = (message: MessageEvent) => {
      let frame;
      try {
        frame = asSessionFrame(JSON.parse(String(message.data)));
      } catch {
        return;
      }
      if (!frame) return;
      if (frame.type === "sync") {
        replayThroughSeq =
          frame.from_seq == null ? null : (frame.through_seq ?? null);
        replayStatus = null;
        replayOwnsStatus = false;
      } else if (frame.type === "durable") {
        cursor.observe(frame.seq);
        handleSocketEvent(
          { ...frame.event, seq: frame.seq },
          {
            isReplay:
              replayThroughSeq !== null && frame.seq <= replayThroughSeq,
            isTransient: false,
          },
        );
      } else if (frame.type === "transient") {
        handleSocketEvent(frame.event, { isReplay: false, isTransient: true });
      }
    };
    ws.onclose = () => {
      cancelWatchdog();
      if (closed || socket !== ws) return;
      socket = null;
      // A socket that never opened is a failed connect; a dropped one checks
      // the conversation again first (its sandbox may have paused).
      if (opened) schedule(RECONNECT_BASE_DELAY_MS);
      else fail();
    };
  };

  async function connect() {
    if (closed) return;
    try {
      assertUsable();
      const [found] =
        await AgentServerConversationService.batchGetAppConversations([
          conversationId,
        ]);
      if (closed) return;
      assertUsable();
      if (!found)
        throw new Error(`Conversation "${conversationId}" was not found.`);
      conversation = found;
      const live = hasLiveRuntime(found);
      // The socket resumes from the cursor the history page returns, which a
      // conversation without a runtime cannot give: read it again then.
      if (
        !historyDelivered ||
        (live && cursor.value === null && historyAfterSeq === null)
      ) {
        const page = await historyClient.fetchQuery(
          conversationHistoryQueryOptions(conversationId, found, environment),
        );
        if (closed) return;
        assertUsable();
        page.events.forEach(deliverEvent);
        historyDelivered = true;
        historyAfterSeq = page.afterSeq;
      }
      deliverStatus(getConversationStatus(found));
      if (!live) {
        failures = 0;
        schedule(RUNTIME_POLL_MS);
        return;
      }
      openSocket(found);
    } catch {
      fail();
    }
  }

  void connect();

  return () => {
    if (closed) return;
    closed = true;
    if (timer) clearTimeout(timer);
    timer = null;
    const ws = socket;
    socket = null;
    if (
      ws &&
      (ws.readyState === WebSocket.CONNECTING ||
        ws.readyState === WebSocket.OPEN)
    ) {
      ws.close();
    }
  };
}
