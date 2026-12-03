import { useCallback, useRef } from "react";
import axios from "axios";
import AutomationService from "#/api/automation-service/automation-service.api";
import { isSdkHttpStatusError } from "#/api/agent-server-compatibility";
import {
  mapServiceErrors,
  normalizeServiceErrors,
  type MappedManifestErrors,
} from "#/manifests/manifest-error-map";
import {
  buildPreflightBody,
  deriveErrorMap,
} from "#/manifests/automation-setup";
import type {
  SetupEntry,
  SetupFormValues,
  SetupRequestBody,
} from "#/manifests/types";

const NO_ERRORS: MappedManifestErrors = { fieldErrors: {}, formErrors: [] };

/**
 * Preflight reports a trigger whose event source is not registered yet, but
 * the create endpoints a template uses accept one: its events start runs once
 * the source is registered. The Events tab says so; it does not block.
 */
const SOURCE_NOT_CONFIGURED = "event_source_not_configured";

/** What a deployment that does not serve the validate endpoint answers with. */
const NOT_IMPLEMENTED_STATUSES = [404, 501];

/**
 * Whether a failed preflight means "this deployment does not implement it".
 * Local calls throw an `AxiosError` and cloud calls throw the shared client's
 * `HttpError`, so both shapes are read.
 */
function isPreflightUnimplemented(error: unknown): boolean {
  return NOT_IMPLEMENTED_STATUSES.some(
    (status) =>
      isSdkHttpStatusError(error, status) ||
      (axios.isAxiosError(error) && error.response?.status === status),
  );
}

/**
 * Stage 6 — ask the service whether a draft is valid before anything is created.
 *
 * The service is the authoritative validator, so what it receives is the derived
 * payload rather than the raw form values: what is checked is exactly what would
 * be sent. Errors come back addressed by payload path and are translated back to
 * fields through the map derived from that same builder.
 *
 * Resolves to null when there is no verdict — the entry has no draft to check,
 * the deployment does not implement preflight, a newer run has already
 * superseded this one, or the request failed. A missing preflight is not a
 * failure: local checks and the create response still stand between the user
 * and a bad configuration. Only a deployment without the endpoint is an
 * expected failure though, so any other one is reported.
 */
export function useSetupPreflight(entry: SetupEntry) {
  const latestRequestRef = useRef(0);

  return useCallback(
    async (
      formValues: SetupFormValues,
      selectedTrigger?: string | null,
      selectedAction?: string | null,
      cloneProviders?: readonly string[],
    ): Promise<MappedManifestErrors | null> => {
      try {
        // Deriving the body is inside the guard too: a bundle entry resolves
        // the create endpoint here, and an interface manifest published before
        // bundles declares none. That is the same "cannot be checked" as a
        // validator that will not answer, and left outside it rejected a
        // promise no caller handles - which reads as a Continue button that
        // does nothing at all.
        const body = buildPreflightBody(
          entry,
          formValues,
          selectedTrigger,
          selectedAction,
          cloneProviders,
        );
        if (!body) return null;

        latestRequestRef.current += 1;
        const requestId = latestRequestRef.current;

        const result = await AutomationService.validateDraft(body);
        if (requestId !== latestRequestRef.current) return null;
        if (result?.valid) return NO_ERRORS;
        const errors = (result?.errors ?? []).filter(
          (error) => error.code !== SOURCE_NOT_CONFIGURED,
        );
        if (result && errors.length === 0) return NO_ERRORS;

        return mapServiceErrors(
          normalizeServiceErrors(
            result && { ...result, errors },
            body.draft as SetupRequestBody,
          ),
          deriveErrorMap(entry, selectedTrigger, selectedAction),
        );
      } catch (error) {
        // A broken validator and an unimplemented one degrade to the same
        // advisory "no verdict", so the only thing that separates them is this
        // line. Without it a service returning 500 on every draft is invisible.
        if (!isPreflightUnimplemented(error)) {
          console.warn("Automation setup preflight failed:", error);
        }
        return null;
      }
    },
    [entry],
  );
}
