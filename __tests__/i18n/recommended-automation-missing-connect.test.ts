import i18next from "i18next";
import { describe, expect, it } from "vitest";

import translations from "#/i18n/translation.json";
import { MISSING_CONNECT_I18N_KEY } from "#/components/features/automations/recommended-automations-section";

type Translations = Record<string, Record<string, string>>;

async function missingConnect(lng: string, count: number) {
  const resources: Record<string, { translation: Record<string, string> }> = {};
  for (const [key, byLang] of Object.entries(translations as Translations)) {
    if (!key.startsWith(MISSING_CONNECT_I18N_KEY)) continue;
    for (const [lang, value] of Object.entries(byLang)) {
      resources[lang] ??= { translation: {} };
      resources[lang].translation[key] = value;
    }
  }
  const instance = i18next.createInstance();
  await instance.init({ lng, fallbackLng: "en", resources });
  return instance.t(MISSING_CONNECT_I18N_KEY, { count });
}

describe("RECOMMENDED_AUTOMATIONS$MISSING_CONNECT plurals", () => {
  it("uses the singular for one integration in English", async () => {
    expect(await missingConnect("en", 1)).toBe(
      "1 integration to connect before launch",
    );
    expect(await missingConnect("en", 2)).toBe(
      "2 integrations to connect before launch",
    );
  });

  it("uses each language's own plural forms instead of falling back to English", async () => {
    expect(await missingConnect("de", 1)).toBe(
      "1 Integration vor dem Start verbinden",
    );
    expect(await missingConnect("fr", 2)).toBe(
      "2 intégrations à connecter avant le lancement",
    );
    expect(await missingConnect("zh-CN", 1)).toBe("启动前需连接 1 个集成");
  });

  it("resolves every Ukrainian plural category", async () => {
    expect(await missingConnect("uk", 1)).toContain("інтеграцію");
    expect(await missingConnect("uk", 3)).toContain("інтеграції");
    expect(await missingConnect("uk", 5)).toContain("інтеграцій");
  });
});
