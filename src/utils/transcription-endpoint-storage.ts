export const TRANSCRIPTION_ENDPOINT_STORAGE_KEY =
  "openhands-transcription-endpoint";

/** Legacy sessionStorage key migrated into localStorage on read. */
export const TRANSCRIPTION_API_KEY_STORAGE_KEY =
  "openhands-transcription-api-key";

export const DEFAULT_TRANSCRIPTION_MODEL = "whisper-1";

/** OpenAI-compatible `/audio/transcriptions` provider, kept in this browser only. */
export interface TranscriptionEndpoint {
  baseUrl: string;
  apiKey: string;
  model: string;
}

const EMPTY_TRANSCRIPTION_ENDPOINT: TranscriptionEndpoint = {
  baseUrl: "",
  apiKey: "",
  model: "",
};

const readString = (value: unknown): string =>
  typeof value === "string" ? value.trim() : "";

export function readTranscriptionEndpoint(): TranscriptionEndpoint {
  if (typeof window === "undefined") return EMPTY_TRANSCRIPTION_ENDPOINT;

  try {
    const stored = JSON.parse(
      window.localStorage.getItem(TRANSCRIPTION_ENDPOINT_STORAGE_KEY) ?? "{}",
    );
    const baseUrl = readString(stored?.baseUrl);
    const model = readString(stored?.model);
    const storedApiKey = readString(stored?.apiKey);
    const legacyApiKey = readString(
      window.sessionStorage.getItem(TRANSCRIPTION_API_KEY_STORAGE_KEY),
    );
    const apiKey = storedApiKey || legacyApiKey;

    if (legacyApiKey) {
      if (!storedApiKey) {
        window.localStorage.setItem(
          TRANSCRIPTION_ENDPOINT_STORAGE_KEY,
          JSON.stringify({ baseUrl, apiKey: legacyApiKey, model }),
        );
      }
      window.sessionStorage.removeItem(TRANSCRIPTION_API_KEY_STORAGE_KEY);
    }

    return {
      baseUrl,
      apiKey,
      model,
    };
  } catch {
    return EMPTY_TRANSCRIPTION_ENDPOINT;
  }
}

export function writeTranscriptionEndpoint(
  update: Partial<TranscriptionEndpoint>,
): void {
  try {
    const next = { ...readTranscriptionEndpoint(), ...update };
    window.localStorage.setItem(
      TRANSCRIPTION_ENDPOINT_STORAGE_KEY,
      JSON.stringify(next),
    );
    window.sessionStorage.removeItem(TRANSCRIPTION_API_KEY_STORAGE_KEY);
  } catch {
    // Ignore storage failures; dictation falls back to browser recognition.
  }
}
