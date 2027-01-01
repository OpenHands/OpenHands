import { create } from "zustand";
import type { ErrorClassification } from "@openhands/typescript-client";

/**
 * "connection" errors auto-clear once connectivity recovers; "conversation"
 * errors (e.g. a wrong API key) are sticky and clear only on an explicit user
 * action (dismiss, retry, new message).
 */
export type ErrorMessageType = "connection" | "conversation";

/**
 * Which agent reported the error. The main (code) agent and the planning
 * sub-conversation run on separate sockets, so their failures must not share a
 * slot: a planner error used to replace the code agent's error (and its
 * recovery action) and the reverse.
 */
export type ErrorMessageRole = "main" | "planner";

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
  /** The same four fields for the planning sub-conversation's socket. */
  plannerErrorMessage: string | null;
  plannerErrorType: ErrorMessageType | null;
  plannerErrorCode: string | null;
  plannerErrorClassification: ErrorClassification | null;
}

interface ErrorMessageActions {
  setErrorMessage: (
    message: string,
    type?: ErrorMessageType,
    code?: string | null,
    classification?: ErrorClassification | null,
  ) => void;
  /** Clears the main (code) agent's error only. */
  removeErrorMessage: () => void;
  /** Clears the error only when it is a transient connection error. */
  clearConnectionError: () => void;

  setPlannerErrorMessage: (
    message: string,
    type?: ErrorMessageType,
    code?: string | null,
    classification?: ErrorClassification | null,
  ) => void;
  /** Clears the planner's error only. */
  removePlannerErrorMessage: () => void;
  /** Clears the planner error only when it is a transient connection error. */
  clearPlannerConnectionError: () => void;

  /**
   * Clears both roles. Used where the whole conversation goes away (switching
   * conversations, starting a new one), never for a single banner's dismiss.
   */
  removeAllErrorMessages: () => void;
}

type ErrorMessageStore = ErrorMessageState & ErrorMessageActions;

const initialState: ErrorMessageState = {
  errorMessage: null,
  errorType: null,
  errorCode: null,
  errorClassification: null,
  plannerErrorMessage: null,
  plannerErrorType: null,
  plannerErrorCode: null,
  plannerErrorClassification: null,
};

const mainSlotCleared: Pick<
  ErrorMessageState,
  "errorMessage" | "errorType" | "errorCode" | "errorClassification"
> = {
  errorMessage: null,
  errorType: null,
  errorCode: null,
  errorClassification: null,
};

const plannerSlotCleared: Pick<
  ErrorMessageState,
  | "plannerErrorMessage"
  | "plannerErrorType"
  | "plannerErrorCode"
  | "plannerErrorClassification"
> = {
  plannerErrorMessage: null,
  plannerErrorType: null,
  plannerErrorCode: null,
  plannerErrorClassification: null,
};

export const useErrorMessageStore = create<ErrorMessageStore>((set) => ({
  ...initialState,

  setErrorMessage: (
    message: string,
    type: ErrorMessageType = "conversation",
    code: string | null = null,
    classification: ErrorClassification | null = null,
  ) =>
    set(() => ({
      errorMessage: message,
      errorType: type,
      errorCode: code,
      errorClassification: classification,
    })),

  removeErrorMessage: () => set(() => mainSlotCleared),

  clearConnectionError: () =>
    set((state) =>
      state.errorType === "connection" ? mainSlotCleared : state,
    ),

  setPlannerErrorMessage: (
    message: string,
    type: ErrorMessageType = "conversation",
    code: string | null = null,
    classification: ErrorClassification | null = null,
  ) =>
    set(() => ({
      plannerErrorMessage: message,
      plannerErrorType: type,
      plannerErrorCode: code,
      plannerErrorClassification: classification,
    })),

  removePlannerErrorMessage: () => set(() => plannerSlotCleared),

  clearPlannerConnectionError: () =>
    set((state) =>
      state.plannerErrorType === "connection" ? plannerSlotCleared : state,
    ),

  removeAllErrorMessages: () => set(() => ({ ...initialState })),
}));
