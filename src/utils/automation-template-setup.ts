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
  SetupBlock,
  SetupEntry,
  SetupFieldType,
  SetupFormFields,
  SetupFormValues,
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

  return promptDraft(payload, payload.prompt);
}

/** Bundles and uploads have no editable prompt. Keep their active answers
 * as text alongside the editor's structured schedule and profile fields. */
export function templateHelpDraft(
  entry: SetupEntry,
  payload: SetupRequestBody | null,
  fields: SetupFormFields,
  values: SetupFormValues,
): AutomationSetupDraft {
  const answers = Object.entries(fields).flatMap(([name, field]) => {
    const value = values[name];
    if (field.type === "tarball-upload" || value == null || value === "") {
      return [];
    }
    const answer = Array.isArray(value) ? value.join(", ") : String(value);
    return [`${field.label}: ${answer}`];
  });
  const prompt = [entry.name, entry.description, ...answers].join("\n");
  return promptDraft(payload ?? {}, prompt);
}

function promptDraft(
  payload: SetupRequestBody,
  prompt: string,
): AutomationSetupDraft {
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

/**
 * A connection a template needs without naming it: the provider its repository
 * picker lists. The setup page lists it beside the integrations the manifest
 * names, saying which field it comes from.
 */
export interface RepositoryProviderConnection {
  /** The provider, which is also its integration catalog id. */
  id: string;
  /** The label of the repository field that lists its repositories. */
  fieldLabel: string;
}

/** Every field a setup can show, whichever trigger and action are chosen. */
function allSetupFields(setup: SetupBlock): SetupFormFields {
  return Object.assign(
    {},
    ...Object.values(setup.form.triggers ?? {}),
    setup.form.args,
    ...Object.values(setup.actions ?? {}).map((action) => action?.args ?? {}),
  );
}

/**
 * The repository providers a template needs but its manifest names nowhere,
 * neither as an integration nor as a built-in one. Once a manifest names the
 * provider, it is listed as declared and this returns nothing for it.
 */
export function getRepositoryProviderConnections(
  setup: SetupBlock,
  namedIds: readonly string[],
): RepositoryProviderConnection[] {
  const connections = new Map<string, RepositoryProviderConnection>();
  Object.values(allSetupFields(setup)).forEach((field) => {
    if (field.type !== "repo-picker" || !field.provider) return;
    if (namedIds.includes(field.provider)) return;
    if (connections.has(field.provider)) return;
    connections.set(field.provider, {
      id: field.provider,
      fieldLabel: field.label,
    });
  });
  return [...connections.values()];
}

/** A form field that names the secret a script reads an integration's token from. */
export interface TokenSecretField {
  name: string;
  /** The secret name used until the user answers the field. */
  defaultName: string;
}

/**
 * The field naming the secret a template's script reads an integration's
 * token from, recognised by its data rather than its name: its default is a
 * secret name that integration's connection saves the token as. Null when the
 * template reads no such secret.
 */
export function findTokenSecretField(
  setup: SetupBlock,
  credentialSecretNames: readonly string[],
): TokenSecretField | null {
  const match = Object.entries(allSetupFields(setup)).find(
    ([, field]) =>
      typeof field.default === "string" &&
      credentialSecretNames.includes(field.default),
  );
  return match
    ? { name: match[0], defaultName: match[1].default as string }
    : null;
}
