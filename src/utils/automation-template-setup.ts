/**
 * Pure helpers the template setup page uses to lay a manifest's form out the
 * way the automation editor is laid out, and to hand its answers to that
 * editor.
 */
import type {
  AutomationSetupDraft,
  AutomationSetupFormPatch,
} from "#/api/automation-setup-types";
import type { AutomationRepository } from "#/types/automation";
import type {
  SetupFieldType,
  SetupFormFields,
  SetupRequestBody,
} from "#/manifests/types";
import { formatAutomationRepositories } from "#/utils/automation-repo-sources";
import { cronToScheduleFields } from "#/utils/automation-schedule";

/** Field types that are the substance of a template, never a tweak. */
const ESSENTIAL_FIELD_TYPES: ReadonlySet<SetupFieldType> = new Set([
  "repo-picker",
  "plugin-sources",
  "tarball-upload",
]);

export interface TemplateFieldGroups {
  /** Asked up front, in the Action section. */
  essential: SetupFormFields;
  /** Already answered by a default, so grouped under Template Options. */
  options: SetupFormFields;
}

function hasDefault(value: unknown): boolean {
  return value !== undefined && value !== null && value !== "";
}

/**
 * Split a template's non-trigger fields into what the user has to answer and
 * what already has a working default. The manifest states neither group: a
 * required field with no default, or a field naming what the automation works
 * on, has to be asked; everything else can be left alone.
 */
export function groupTemplateFields(
  fields: SetupFormFields,
): TemplateFieldGroups {
  const essential: SetupFormFields = {};
  const options: SetupFormFields = {};
  for (const [name, field] of Object.entries(fields)) {
    const isEssential =
      ESSENTIAL_FIELD_TYPES.has(field.type) ||
      (field.required && !hasDefault(field.default));
    if (isEssential) essential[name] = field;
    else options[name] = field;
  }
  return { essential, options };
}

function stringValue(value: SetupRequestBody[string]): string {
  return typeof value === "string" ? value : "";
}

function triggerForm(
  trigger: SetupRequestBody[string],
): AutomationSetupFormPatch {
  if (!trigger || typeof trigger !== "object" || Array.isArray(trigger)) {
    return {};
  }
  const timezone = stringValue(trigger.timezone);
  if (trigger.type === "event") {
    const on = Array.isArray(trigger.on)
      ? trigger.on.filter((key) => typeof key === "string").join(",")
      : stringValue(trigger.on);
    return {
      triggerKind: "event",
      eventSource: stringValue(trigger.source),
      eventKey: on,
      eventFilter: stringValue(trigger.filter),
    };
  }
  if (trigger.type === "cron") {
    return {
      triggerKind: "cron",
      ...cronToScheduleFields(stringValue(trigger.schedule)),
      ...(timezone ? { timezone } : {}),
    };
  }
  return {};
}

function repositoriesOf(
  repos: SetupRequestBody[string],
): AutomationRepository[] {
  if (!Array.isArray(repos)) return [];
  return repos.flatMap((repo) =>
    repo &&
    typeof repo === "object" &&
    !Array.isArray(repo) &&
    typeof repo.url === "string"
      ? [repo as unknown as AutomationRepository]
      : [],
  );
}

/**
 * The automation editor's draft for a prompt template's create request, so
 * "Customize" opens the editor already holding the template's answers. Only a
 * prompt request carries everything the editor can show; a bundle, plugin or
 * upload request returns null.
 */
export function templatePayloadToSetupDraft(
  payload: SetupRequestBody | null,
): AutomationSetupDraft | null {
  if (!payload || typeof payload.prompt !== "string") return null;
  if (payload.plugins !== undefined || payload.tarball_path !== undefined) {
    return null;
  }

  const prompt = payload.prompt;
  const timeout = payload.timeout;
  const form: AutomationSetupFormPatch = {
    kind: "prompt",
    name: stringValue(payload.name),
    prompt,
    repository: formatAutomationRepositories(repositoriesOf(payload.repos)),
    model: stringValue(payload.model),
    agentProfileId: stringValue(payload.agent_profile_id),
    ...(typeof timeout === "number"
      ? { showTimeout: true, timeoutSeconds: String(timeout) }
      : {}),
    ...triggerForm(payload.trigger),
  };
  return { kind: "prompt", prompt, form };
}
