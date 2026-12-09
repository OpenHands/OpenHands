import { create } from "zustand";
import type { ErrorClassification } from "@openhands/typescript-client";
import {
  isAcpAuthErrorCode,
  REQUEST_ERROR_CODE,
} from "#/utils/acp-error-codes";

/**
 * "connection" errors auto-clear once connectivity recovers; "conversation"
 * errors (e.g. a wrong API key) are sticky and clear only on an explicit user
 * action (dismiss, retry, new message).
 */
export type ErrorMessageType = "connection" | "conversation";

interface ErrorMessageState {
  errorMessage: string | null;
  errorType: ErrorMessageType | null;
  /**
   * Structured error code from a ConversationErrorEvent/ServerErrorEvent (e.g.
   * "ACPAuthRequired"), used to render a code-specific header + recovery action.
   * null for errors that carry no code (connection errors, plain strings).
   */
  errorCode: string | null;
  errorClassification: ErrorClassification | null;
}

interface ErrorMessageActions {
  setErrorMessage: (
    message: string,
    type?: ErrorMessageType,
    code?: string | null,
    classification?: ErrorClassification | null,
  ) => void;
  removeErrorMessage: () => void;
  /** Clears the error only when it is a transient connection error. */
  clearConnectionError: () => void;
}

type ErrorMessageStore = ErrorMessageState & ErrorMessageActions;

const initialState: ErrorMessageState = {
  errorMessage: null,
  errorType: null,
  errorCode: null,
  errorClassification: null,
};

const LEADING_BRACKET_PREFIX_RE = /^\s*\[[^\]]*\]\s*/;

function normalizeErrorMessage(message: string): string {
  return message.replace(LEADING_BRACKET_PREFIX_RE, "").trim().toLowerCase();
}

/**
 * Local ACP agents emit an ACPAuthRequired event (e.g. "[-32000] Authentication
 * required") followed milliseconds later by a generic environment RequestError
 * (or untyped) event with the same detail without the bracketed prefix (#20357).
 * Merge the cleaner message while preserving ACPAuthRequired so the banner keeps
 * its "Update credentials" recovery action.
 */
function shouldMergeAcpAuthFollowUp(
  state: ErrorMessageState,
  message: string,
  type: ErrorMessageType,
  code: string | null,
): boolean {
  if (
    state.errorType !== "conversation" ||
    type !== "conversation" ||
    !isAcpAuthErrorCode(state.errorCode) ||
    state.errorMessage === null ||
    (code !== REQUEST_ERROR_CODE && code !== null)
  ) {
    return false;
  }

  const normalizedCurrent = normalizeErrorMessage(state.errorMessage);
  return (
    normalizedCurrent.length > 0 &&
    normalizedCurrent === normalizeErrorMessage(message)
  );
}

export const useErrorMessageStore = create<ErrorMessageStore>((set) => ({
  ...initialState,

  setErrorMessage: (
    message: string,
    type: ErrorMessageType = "conversation",
    code: string | null = null,
    classification: ErrorClassification | null = null,
  ) =>
    set((state) => {
      if (shouldMergeAcpAuthFollowUp(state, message, type, code)) {
        return {
          errorMessage: message,
          errorType: type,
          errorCode: state.errorCode,
          errorClassification: classification ?? state.errorClassification,
        };
      }
      return {
        errorMessage: message,
        errorType: type,
        errorCode: code,
        errorClassification: classification,
      };
    }),

  removeErrorMessage: () => set(() => ({ ...initialState })),

  clearConnectionError: () =>
    set((state) =>
      state.errorType === "connection" ? { ...initialState } : state,
    ),
}));
