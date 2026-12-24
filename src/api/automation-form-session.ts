import {
  resolveAutomationSetupPlugins,
  serializeAutomationSetupPluginList,
} from "#/api/automation-setup-plugins";
import type {
  AutomationSetupDraft,
  AutomationSetupField,
  AutomationSetupFieldUpdateSource,
  AutomationSetupFormPatch,
  AutomationSetupFormValues,
  AutomationSetupKind,
  AutomationSetupPatchResult,
  AutomationSetupTriggerKind,
  AutomationSetupFrequency,
} from "#/api/automation-setup-types";
import type {
  AutomationRepository,
  AutomationVisibility,
} from "#/types/automation";
import { readAutomationRepositories } from "#/utils/automation-preset-sources";
import { formatRunBudgetInput } from "#/utils/automation-run-budget";

const AUTOMATION_FORM_SESSION_CHANGED_EVENT =
  "openhands:automation-form-session-changed";

export const PENDING_AUTOMATION_SETUP_ID = "pending-new-automation";

export function isPendingAutomationSetupId(
  conversationId: string | null | undefined,
): boolean {
  return conversationId === PENDING_AUTOMATION_SETUP_ID;
}
const AUTOMATION_SETUP_KINDS: AutomationSetupKind[] = [
  "prompt",
  "plugin",
  "custom",
];
const AUTOMATION_SETUP_TRIGGER_KINDS: AutomationSetupTriggerKind[] = [
  "cron",
  "event",
];
const AUTOMATION_SETUP_FREQUENCIES: AutomationSetupFrequency[] = [
  "once",
  "hourly",
  "daily",
  "weekdays",
  "weekly",
  "custom",
];
const STRING_FIELDS = [
  "name",
  "runAsUserId",
  "factoryId",
  "prompt",
  "repository",
  "pluginSource",
  "pluginRef",
  "pluginList",
  "pluginConfig",
  "customCode",
  "entrypoint",
  "setupScriptPath",
  "setupScript",
  "time",
  "scheduleDateTime",
  "timezone",
  "weekday",
  "customSchedule",
  "eventSource",
  "eventKey",
  "eventFilter",
  "model",
  "agentProfileId",
  "timeoutSeconds",
  "runBudgetUsd",
] as const satisfies readonly AutomationSetupField[];

const sessions = new Map<string, AutomationSetupDraft>();

function isAutomationSetupKind(value: unknown): value is AutomationSetupKind {
  return (
    typeof value === "string" &&
    AUTOMATION_SETUP_KINDS.includes(value as AutomationSetupKind)
  );
}

function isAutomationVisibility(value: unknown): value is AutomationVisibility {
  return value === "organization" || value === "private";
}

function isStoredRunBudget(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isFinite(value) && value > 0)
  );
}

function normalizeString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function normalizeFormPatch(value: unknown): AutomationSetupFormPatch {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return {};
  }

  const source = value as Record<string, unknown>;
  const form: AutomationSetupFormPatch = {};
  for (const field of STRING_FIELDS) {
    const fieldValue = normalizeString(source[field]);
    if (fieldValue !== null) form[field] = fieldValue;
  }
  if (isAutomationSetupKind(source.kind)) form.kind = source.kind;
  if (
    typeof source.triggerKind === "string" &&
    AUTOMATION_SETUP_TRIGGER_KINDS.includes(
      source.triggerKind as AutomationSetupTriggerKind,
    )
  ) {
    form.triggerKind = source.triggerKind as AutomationSetupTriggerKind;
  }
  if (
    typeof source.frequency === "string" &&
    AUTOMATION_SETUP_FREQUENCIES.includes(
      source.frequency as AutomationSetupFrequency,
    )
  ) {
    form.frequency = source.frequency as AutomationSetupFrequency;
  }
  if (typeof source.showTimeout === "boolean") {
    form.showTimeout = source.showTimeout;
  }
  if (isAutomationVisibility(source.visibility)) {
    form.visibility = source.visibility;
  }
  if (typeof source.allHandsMode === "boolean") {
    form.allHandsMode = source.allHandsMode;
  }
  return form;
}

function normalizeFieldMetadata(
  value: AutomationSetupDraft["fieldMetadata"],
): AutomationSetupDraft["fieldMetadata"] {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return undefined;
  }

  const metadata: AutomationSetupDraft["fieldMetadata"] = {};
  for (const [field, entry] of Object.entries(value)) {
    if (
      typeof entry === "object" &&
      entry !== null &&
      !Array.isArray(entry) &&
      (entry.updatedBy === "agent" || entry.updatedBy === "user") &&
      typeof entry.updatedAt === "string" &&
      typeof entry.userDirty === "boolean"
    ) {
      metadata[field as AutomationSetupField] = entry;
    }
  }
  return Object.keys(metadata).length > 0 ? metadata : undefined;
}

function normalizeDraft(value: AutomationSetupDraft): AutomationSetupDraft {
  const form = normalizeFormPatch(value.form);
  const prompt = form.prompt ?? value.prompt;
  const kind = form.kind ?? value.kind;
  if (typeof prompt !== "string" || !isAutomationSetupKind(kind)) {
    return { prompt: "", kind: "prompt" };
  }

  const plugins = Array.isArray(value.plugins)
    ? value.plugins.filter(
        (plugin): plugin is string => typeof plugin === "string",
      )
    : [];
  const pluginEntries = resolveAutomationSetupPlugins(form, plugins);
  const pluginSources = pluginEntries
    .map((entry) => entry.source.trim())
    .filter(Boolean);
  const normalizedForm: AutomationSetupFormPatch = {
    ...form,
    prompt,
    kind,
    pluginList:
      pluginEntries.length > 0
        ? serializeAutomationSetupPluginList(pluginEntries)
        : "",
    pluginSource: pluginEntries[0]?.source ?? "",
    pluginRef: pluginEntries[0]?.ref ?? "",
  };
  const normalizedPlugins = pluginSources;
  const fieldMetadata = normalizeFieldMetadata(value.fieldMetadata);
  const editingAutomationId =
    typeof value.editingAutomationId === "string"
      ? value.editingAutomationId.trim()
      : "";
  const existingCustomTarballPath =
    typeof value.existingCustomTarballPath === "string"
      ? value.existingCustomTarballPath.trim()
      : "";
  const existingRepositories = readAutomationRepositories(
    value.existingRepositories,
  );
  const existingEventTrigger =
    value.existingEventTrigger &&
    typeof value.existingEventTrigger === "object" &&
    !Array.isArray(value.existingEventTrigger)
      ? value.existingEventTrigger
      : null;
  const serverDraftId =
    typeof value.serverDraftId === "string" ? value.serverDraftId.trim() : "";
  const savedDraftRequestKey =
    serverDraftId && typeof value.savedDraftRequestKey === "string"
      ? value.savedDraftRequestKey
      : "";
  const materializedAutomationId =
    typeof value.materializedAutomationId === "string"
      ? value.materializedAutomationId.trim()
      : null;
  const factoryId =
    typeof value.factoryId === "string" ? value.factoryId.trim() : "";
  const templateId =
    typeof value.templateId === "string" ? value.templateId.trim() : "";
  const appliedAgentEventIds = Array.isArray(value.appliedAgentEventIds)
    ? [
        ...new Set(
          value.appliedAgentEventIds.filter((id) => typeof id === "string"),
        ),
      ]
    : undefined;

  return {
    prompt,
    kind,
    ...(normalizedPlugins.length > 0 ? { plugins: normalizedPlugins } : {}),
    form: normalizedForm,
    ...(templateId ? { templateId } : {}),
    ...(editingAutomationId ? { editingAutomationId } : {}),
    ...(value.existingPluginSpec
      ? { existingPluginSpec: value.existingPluginSpec }
      : {}),
    ...(existingCustomTarballPath ? { existingCustomTarballPath } : {}),
    ...(existingRepositories.length > 0 ? { existingRepositories } : {}),
    ...(value.canUpdateRepositories === true
      ? { canUpdateRepositories: true }
      : {}),
    ...(existingEventTrigger ? { existingEventTrigger } : {}),
    ...(isAutomationVisibility(value.existingVisibility)
      ? { existingVisibility: value.existingVisibility }
      : {}),
    ...(isStoredRunBudget(value.existingMaxBudgetPerRun)
      ? { existingMaxBudgetPerRun: value.existingMaxBudgetPerRun }
      : {}),
    ...(value.generatedEventKey === true ? { generatedEventKey: true } : {}),
    ...(typeof value.existingAllHandsMode === "boolean"
      ? { existingAllHandsMode: value.existingAllHandsMode }
      : {}),
    ...(serverDraftId ? { serverDraftId } : {}),
    ...(savedDraftRequestKey ? { savedDraftRequestKey } : {}),
    ...(materializedAutomationId ? { materializedAutomationId } : {}),
    ...(factoryId ? { factoryId } : {}),
    ...(fieldMetadata ? { fieldMetadata } : {}),
    ...(appliedAgentEventIds && appliedAgentEventIds.length > 0
      ? { appliedAgentEventIds }
      : {}),
  };
}

function isEmptyValue(value: AutomationSetupFormValues[AutomationSetupField]) {
  if (typeof value === "string") return value.trim() === "";
  return value === false;
}

function eventDetail(
  conversationId: string,
  draft: AutomationSetupDraft | null,
  result?: AutomationSetupPatchResult,
) {
  return { conversationId, draft, result };
}

function notifySessionChanged(
  conversationId: string,
  draft: AutomationSetupDraft | null,
  result?: AutomationSetupPatchResult,
) {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent(AUTOMATION_FORM_SESSION_CHANGED_EVENT, {
      detail: eventDetail(conversationId, draft, result),
    }),
  );
}

export function initializeAutomationFormSession(
  conversationId: string,
  draft: AutomationSetupDraft,
) {
  sessions.set(conversationId, normalizeDraft(draft));
}

/** Record the repositories an edited automation clones after a save. */
export function setAutomationFormSessionRepositories(
  conversationId: string,
  repositories: AutomationRepository[],
) {
  const existing = sessions.get(conversationId);
  if (!existing) return;
  sessions.set(
    conversationId,
    normalizeDraft({ ...existing, existingRepositories: repositories }),
  );
}

/** Record an edited automation's run budget after a save. */
export function setAutomationFormSessionMaxBudgetPerRun(
  conversationId: string,
  maxBudgetPerRun: number | null | undefined,
  options: { untouchedRunBudgetUsd?: string } = {},
) {
  const existing = sessions.get(conversationId);
  if (!existing) return;
  const { existingMaxBudgetPerRun: _previous, ...rest } = existing;
  // With untouchedRunBudgetUsd, the text is reconciled only while it still
  // reads as it did when the save was sent: an edit since then is kept.
  const reconcileText =
    options.untouchedRunBudgetUsd === undefined ||
    (rest.form?.runBudgetUsd ?? "") === options.untouchedRunBudgetUsd;
  sessions.set(
    conversationId,
    normalizeDraft(
      maxBudgetPerRun === undefined
        ? rest
        : {
            ...rest,
            existingMaxBudgetPerRun: maxBudgetPerRun,
            // The form then compares the next save against what was saved.
            ...(reconcileText
              ? {
                  form: {
                    ...rest.form,
                    runBudgetUsd: formatRunBudgetInput(maxBudgetPerRun),
                  },
                }
              : {}),
          },
    ),
  );
}

/** Record the request last saved to the session's server draft. */
export function setAutomationFormSessionSavedDraftRequestKey(
  conversationId: string,
  savedDraftRequestKey: string,
) {
  const existing = sessions.get(conversationId);
  if (!existing) return;
  sessions.set(
    conversationId,
    normalizeDraft({ ...existing, savedDraftRequestKey }),
  );
}

export function getAutomationFormSession(
  conversationId: string | null | undefined,
): AutomationSetupDraft | null {
  if (!conversationId) return null;
  return sessions.get(conversationId) ?? null;
}

export function patchAutomationFormSession(
  conversationId: string,
  patch: AutomationSetupFormPatch,
  options: {
    source: AutomationSetupFieldUpdateSource;
    overwriteUserEdits?: boolean;
    derivedFields?: readonly AutomationSetupField[];
    eventId?: string | null;
    updatedAt?: string;
  },
): AutomationSetupPatchResult {
  const existing = sessions.get(conversationId);
  const result: AutomationSetupPatchResult = {
    applied: [],
    skipped: [],
    duplicate: false,
  };
  if (!existing) return result;

  if (
    options.source === "agent" &&
    options.eventId &&
    existing.appliedAgentEventIds?.includes(options.eventId)
  ) {
    return { ...result, duplicate: true };
  }

  const normalizedPatch = normalizeFormPatch(patch);
  const nextForm: AutomationSetupFormPatch = { ...(existing.form ?? {}) };
  const nextMetadata: NonNullable<AutomationSetupDraft["fieldMetadata"]> = {
    ...(existing.fieldMetadata ?? {}),
  };
  const updatedAt = options.updatedAt ?? new Date().toISOString();

  for (const [fieldName, value] of Object.entries(normalizedPatch)) {
    const field = fieldName as AutomationSetupField;
    if (
      existing.existingPluginSpec &&
      [
        "kind",
        "prompt",
        "repository",
        "pluginSource",
        "pluginRef",
        "pluginList",
        "customCode",
        "entrypoint",
        "setupScriptPath",
        "setupScript",
        "model",
        "agentProfileId",
      ].includes(field)
    ) {
      result.skipped.push(field);
      continue;
    }
    const currentValue = nextForm[field];
    const metadata = nextMetadata[field];
    const userDirty = metadata?.userDirty === true;
    if (
      options.source === "agent" &&
      userDirty &&
      !options.overwriteUserEdits
    ) {
      result.skipped.push(field);
      continue;
    }
    if (
      options.source === "agent" &&
      metadata?.updatedAt &&
      metadata.updatedAt > updatedAt &&
      !options.overwriteUserEdits
    ) {
      result.skipped.push(field);
      continue;
    }
    if (
      options.source === "agent" &&
      currentValue !== undefined &&
      !isEmptyValue(currentValue) &&
      userDirty &&
      !options.overwriteUserEdits
    ) {
      result.skipped.push(field);
      continue;
    }

    (nextForm as Record<string, unknown>)[field] = value;
    if (!options.derivedFields?.includes(field)) {
      nextMetadata[field] = {
        updatedBy: options.source,
        updatedAt,
        userDirty: options.source === "user" || userDirty,
      };
    }
    result.applied.push(field);
  }

  const nextDraft = normalizeDraft({
    ...existing,
    form: nextForm,
    prompt: nextForm.prompt ?? existing.prompt,
    kind: nextForm.kind ?? existing.kind,
    fieldMetadata: nextMetadata,
    appliedAgentEventIds:
      options.source === "agent" && options.eventId
        ? [...(existing.appliedAgentEventIds ?? []), options.eventId]
        : existing.appliedAgentEventIds,
  });

  sessions.set(conversationId, nextDraft);
  notifySessionChanged(conversationId, nextDraft, result);
  return result;
}

export function subscribeAutomationFormSession(
  conversationId: string,
  listener: (
    draft: AutomationSetupDraft | null,
    result?: AutomationSetupPatchResult,
  ) => void,
): () => void {
  if (typeof window === "undefined") return () => {};

  const handler = (event: Event) => {
    const detail = (event as CustomEvent<ReturnType<typeof eventDetail>>)
      .detail;
    if (detail?.conversationId !== conversationId) return;
    listener(detail.draft, detail.result);
  };
  window.addEventListener(AUTOMATION_FORM_SESSION_CHANGED_EVENT, handler);
  return () =>
    window.removeEventListener(AUTOMATION_FORM_SESSION_CHANGED_EVENT, handler);
}

export function __resetAutomationFormSessionsForTests(): void {
  sessions.clear();
}

export function clearAutomationFormSession(conversationId: string) {
  sessions.delete(conversationId);
  notifySessionChanged(conversationId, null);
}
