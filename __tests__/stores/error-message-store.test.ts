import { beforeEach, describe, expect, it } from "vitest";
import { useErrorMessageStore } from "#/stores/error-message-store";

const getState = () => useErrorMessageStore.getState();

describe("error message store", () => {
  beforeEach(() => {
    useErrorMessageStore.setState({
      errorMessage: null,
      errorType: null,
      errorCode: null,
      errorClassification: null,
      plannerErrorMessage: null,
      plannerErrorType: null,
      plannerErrorCode: null,
      plannerErrorClassification: null,
    });
  });

  it("defaults to a sticky conversation error", () => {
    getState().setErrorMessage("boom");
    expect(getState().errorMessage).toBe("boom");
    expect(getState().errorType).toBe("conversation");
  });

  it("tags connection errors when the type is provided", () => {
    getState().setErrorMessage("offline", "connection");
    expect(getState().errorType).toBe("connection");
  });

  it("removeErrorMessage clears any error regardless of type", () => {
    getState().setErrorMessage("boom");
    getState().removeErrorMessage();
    expect(getState().errorMessage).toBeNull();
    expect(getState().errorType).toBeNull();
  });

  it("clearConnectionError clears a transient connection error", () => {
    getState().setErrorMessage("offline", "connection");
    getState().clearConnectionError();
    expect(getState().errorMessage).toBeNull();
    expect(getState().errorType).toBeNull();
  });

  it("clearConnectionError preserves a sticky conversation error", () => {
    getState().setErrorMessage("bad api key");
    getState().clearConnectionError();
    expect(getState().errorMessage).toBe("bad api key");
    expect(getState().errorType).toBe("conversation");
  });

  it("clearConnectionError is a no-op when there is no error", () => {
    getState().clearConnectionError();
    expect(getState().errorMessage).toBeNull();
    expect(getState().errorType).toBeNull();
  });

  it("stores the optional error code and defaults it to null", () => {
    getState().setErrorMessage("boom");
    expect(getState().errorCode).toBeNull();

    getState().setErrorMessage("auth failed", "conversation", "ACPAuthRequired");
    expect(getState().errorCode).toBe("ACPAuthRequired");
  });

  it("stores and clears structured error classifications", () => {
    const classification = {
      kind: "auth" as const,
      retryable: false,
      user_action: "settings" as const,
    };

    getState().setErrorMessage(
      "auth failed",
      "conversation",
      null,
      classification,
    );
    expect(getState().errorClassification).toEqual(classification);

    getState().removeErrorMessage();
    expect(getState().errorClassification).toBeNull();
  });

  it("removeErrorMessage clears the error code too", () => {
    getState().setErrorMessage("auth failed", "conversation", "ACPAuthRequired");
    getState().removeErrorMessage();
    expect(getState().errorCode).toBeNull();
  });

  it("clearConnectionError clears the code for a connection error", () => {
    getState().setErrorMessage("offline", "connection", "SomeCode");
    getState().clearConnectionError();
    expect(getState().errorCode).toBeNull();
  });

  it("keeps planner errors out of the main (code agent) slot", () => {
    getState().setErrorMessage("code agent failed", "conversation", "MainCode");
    getState().setPlannerErrorMessage(
      "planner failed",
      "conversation",
      "PlannerCode",
    );

    expect(getState().errorMessage).toBe("code agent failed");
    expect(getState().errorCode).toBe("MainCode");
    expect(getState().plannerErrorMessage).toBe("planner failed");
    expect(getState().plannerErrorCode).toBe("PlannerCode");
  });

  it("stores the same error kind independently for each role", () => {
    const classification = {
      kind: "auth" as const,
      retryable: false,
      user_action: "settings" as const,
    };

    getState().setErrorMessage(
      "auth failed",
      "conversation",
      "ACPAuthRequired",
    );
    getState().setPlannerErrorMessage(
      "planner auth failed",
      "conversation",
      "ACPAuthRequired",
      classification,
    );

    expect(getState().errorMessage).toBe("auth failed");
    expect(getState().plannerErrorMessage).toBe("planner auth failed");
    expect(getState().errorClassification).toBeNull();
    expect(getState().plannerErrorClassification).toEqual(classification);
  });

  it("dismissing the main error leaves the planner error visible", () => {
    getState().setErrorMessage("code agent failed");
    getState().setPlannerErrorMessage("planner failed");

    getState().removeErrorMessage();

    expect(getState().errorMessage).toBeNull();
    expect(getState().plannerErrorMessage).toBe("planner failed");
  });

  it("dismissing the planner error leaves the main error visible", () => {
    getState().setErrorMessage("code agent failed");
    getState().setPlannerErrorMessage("planner failed");

    getState().removePlannerErrorMessage();

    expect(getState().plannerErrorMessage).toBeNull();
    expect(getState().errorMessage).toBe("code agent failed");
  });

  it("clearPlannerConnectionError clears only a planner connection error", () => {
    getState().setErrorMessage("offline", "connection");
    getState().setPlannerErrorMessage("planner offline", "connection");

    getState().clearPlannerConnectionError();

    expect(getState().plannerErrorMessage).toBeNull();
    expect(getState().errorMessage).toBe("offline");
  });

  it("clearPlannerConnectionError preserves a sticky planner error", () => {
    getState().setPlannerErrorMessage("planner bad api key");

    getState().clearPlannerConnectionError();

    expect(getState().plannerErrorMessage).toBe("planner bad api key");
  });

  it("clearConnectionError leaves the planner error untouched", () => {
    getState().setErrorMessage("offline", "connection");
    getState().setPlannerErrorMessage("planner offline", "connection");

    getState().clearConnectionError();

    expect(getState().errorMessage).toBeNull();
    expect(getState().plannerErrorMessage).toBe("planner offline");
  });

  it("removeAllErrorMessages clears both roles", () => {
    getState().setErrorMessage("code agent failed", "conversation", "MainCode");
    getState().setPlannerErrorMessage(
      "planner failed",
      "conversation",
      "PlannerCode",
    );

    getState().removeAllErrorMessages();

    expect(getState()).toMatchObject({
      errorMessage: null,
      errorType: null,
      errorCode: null,
      errorClassification: null,
      plannerErrorMessage: null,
      plannerErrorType: null,
      plannerErrorCode: null,
      plannerErrorClassification: null,
    });
  });
});
