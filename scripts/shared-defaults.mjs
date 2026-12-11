import { readFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_SHARED_DEFAULTS_PATH = path.resolve(
  __dirname,
  "..",
  "config",
  "defaults.json",
);

export const INVALID_SHARED_DEFAULTS_CODE = "ERR_INVALID_SHARED_DEFAULTS";

const REQUIRED_SECTIONS = {
  versions: {
    agentServer: "nonEmptyString",
    agentCanvas: "nonEmptyString",
    automation: "nonEmptyString",
  },
  compatibility: {
    minimumAgentServer: "nonEmptyString",
  },
  python: {
    uvxRequest: "nonEmptyString",
  },
  images: {
    agentServer: "nonEmptyString",
    agentCanvas: "nonEmptyString",
  },
  ports: {
    agentServer: "positivePort",
    automation: "positivePort",
    proxy: "positivePort",
    vscode: "positivePort",
  },
  paths: {
    stateSubdir: "nonEmptyString",
    conversations: "nonEmptyString",
    bashEvents: "nonEmptyString",
    automationDb: "nonEmptyString",
    canvasBasePath: "nonEmptyString",
    vscodeBasePath: "nonEmptyString",
  },
  packages: {
    agentServer: "nonEmptyString",
    automation: "nonEmptyString",
    tools: "nonEmptyString",
    workspace: "nonEmptyString",
  },
  mars: {
    apiBaseUrl: "nonEmptyString",
    oauthClientId: "string",
  },
  telemetry: {
    // Empty means telemetry off; npm-publish bakes it from a repo variable.
    posthogApiKey: "string",
    posthogHost: "nonEmptyString",
  },
};

function isPlainObject(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const FIELD_VALIDATORS = {
  nonEmptyString: (v) => typeof v === "string" && v.trim().length > 0,
  string: (v) => typeof v === "string",
  positivePort: (v) => Number.isInteger(v) && v > 0 && v <= 65535,
};

function createInvalidDefaultsError(message, missingEntries = []) {
  const error = new Error(message);
  error.code = INVALID_SHARED_DEFAULTS_CODE;
  error.missingEntries = missingEntries;
  return error;
}

/**
 * Validate a parsed `config/defaults.json` object against the shared runtime
 * contract required by the local/desktop launchers and packaging pipeline.
 *
 * @param {unknown} data
 * @param {string} [sourceLabel]
 * @returns {Record<string, any>}
 */
export function validateSharedDefaults(
  data,
  sourceLabel = "config/defaults.json",
) {
  if (!isPlainObject(data)) {
    throw createInvalidDefaultsError(
      `${sourceLabel} is stale or invalid (expected a JSON object). ` +
        "Reinstall or rebuild OpenHands Agent Canvas with a current config/defaults.json.",
    );
  }

  const missing = [];
  for (const [section, fields] of Object.entries(REQUIRED_SECTIONS)) {
    const sectionValue = data[section];
    if (!isPlainObject(sectionValue)) {
      missing.push(section);
      continue;
    }
    for (const [key, kind] of Object.entries(fields)) {
      const validate = FIELD_VALIDATORS[kind];
      if (!validate(sectionValue[key])) {
        missing.push(`${section}.${key}`);
      }
    }
  }

  if (missing.length > 0) {
    throw createInvalidDefaultsError(
      `${sourceLabel} is stale or outdated (missing required entries: ${missing.join(", ")}). ` +
        "Reinstall or rebuild OpenHands Agent Canvas with a current config/defaults.json.",
      missing,
    );
  }

  return data;
}

/**
 * Read, parse, and validate `config/defaults.json`.
 *
 * @param {string} [defaultsPath]
 * @param {string} [sourceLabel]
 * @returns {Record<string, any>}
 */
export function loadSharedDefaults(
  defaultsPath = DEFAULT_SHARED_DEFAULTS_PATH,
  sourceLabel = "config/defaults.json",
) {
  let raw;
  try {
    raw = readFileSync(defaultsPath, "utf-8");
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw createInvalidDefaultsError(
      `${sourceLabel} could not be read (${detail}). ` +
        "Reinstall or rebuild OpenHands Agent Canvas with a current config/defaults.json.",
    );
  }

  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw createInvalidDefaultsError(
      `${sourceLabel} is invalid JSON (${detail}). ` +
        "Reinstall or rebuild OpenHands Agent Canvas with a current config/defaults.json.",
    );
  }

  return validateSharedDefaults(parsed, sourceLabel);
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  const targetPath = process.argv[2]
    ? path.resolve(process.argv[2])
    : DEFAULT_SHARED_DEFAULTS_PATH;
  try {
    loadSharedDefaults(targetPath);
    console.log(`[defaults] Validated ${targetPath}`);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[defaults] ${message}`);
    process.exit(1);
  }
}
