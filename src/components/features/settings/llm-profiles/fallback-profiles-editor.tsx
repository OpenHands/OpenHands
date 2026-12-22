import { useState } from "react";
import { ArrowDown, ArrowUp, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { SettingsDropdownInput } from "#/components/features/settings/settings-dropdown-input";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { settingsListIconActionButtonClassName } from "#/utils/settings-list-classes";
import type { FallbackProfileMode } from "#/utils/llm-profile-fallback";

interface FallbackProfilesEditorProps {
  /** Ordered fallback profile names. */
  value: string[];
  /** Live profile summaries used to resolve labels and add new entries. */
  profiles: ProfileInfo[];
  /** Profile names that cannot be chosen (the profile being edited). */
  excludedNames?: string[];
  onChange: (next: string[]) => void;
  /** Fallback persistence policy after a successful fallback. */
  mode?: FallbackProfileMode;
  onModeChange?: (next: FallbackProfileMode) => void;
  isDisabled?: boolean;
}

/**
 * Ordered fallback chain editor for an LLM profile. The chain is stored on the
 * profile as `fallback_strategy.fallback_llms` and resolved by the SDK's
 * LLMProfileStore; references to profiles that were renamed/deleted stay
 * visible as missing until removed.
 */
export function FallbackProfilesEditor({
  value,
  profiles,
  excludedNames = [],
  onChange,
  mode = "retry_primary",
  onModeChange,
  isDisabled = false,
}: FallbackProfilesEditorProps) {
  const { t } = useTranslation("openhands");
  const [addKey, setAddKey] = useState(0);

  const profilesByName = new Map(
    profiles.map((profile) => [profile.name, profile]),
  );
  const excluded = new Set([...excludedNames, ...value]);
  const availableProfiles = profiles.filter(
    (profile) => !excluded.has(profile.name),
  );

  const move = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= value.length) return;
    const next = [...value];
    [next[index], next[target]] = [next[target], next[index]];
    onChange(next);
  };

  const remove = (name: string) => {
    onChange(value.filter((entry) => entry !== name));
  };

  return (
    <fieldset
      data-testid="fallback-profiles-editor"
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface-raised p-4"
    >
      <legend className="px-1 text-sm font-medium text-contrast">
        {t(I18nKey.SETTINGS$FALLBACK_PROFILES_TITLE)}
      </legend>
      <p className="text-xs leading-5 text-tertiary-alt">
        {t(I18nKey.SETTINGS$FALLBACK_PROFILES_DESCRIPTION)}
      </p>

      {onModeChange ? (
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="fallback-mode-select"
            className="text-sm font-medium text-contrast"
          >
            {t(I18nKey.SETTINGS$FALLBACK_MODE_LABEL)}
          </label>
          <select
            id="fallback-mode-select"
            data-testid="fallback-mode-select"
            value={mode}
            disabled={isDisabled}
            onChange={(event) =>
              onModeChange(event.target.value as FallbackProfileMode)
            }
            className="w-full rounded-lg border border-border bg-surface px-3 py-2 text-sm text-contrast disabled:cursor-not-allowed disabled:opacity-40"
          >
            <option value="retry_primary">
              {t(I18nKey.SETTINGS$FALLBACK_MODE_RETRY_PRIMARY)}
            </option>
            <option value="sticky_session">
              {t(I18nKey.SETTINGS$FALLBACK_MODE_STICKY_SESSION)}
            </option>
          </select>
          <p className="text-xs leading-5 text-tertiary-alt">
            {t(I18nKey.SETTINGS$FALLBACK_MODE_DESCRIPTION)}
          </p>
        </div>
      ) : null}

      {value.length === 0 ? (
        <p data-testid="fallback-profiles-empty" className="text-sm text-muted">
          {t(I18nKey.SETTINGS$FALLBACK_PROFILES_EMPTY)}
        </p>
      ) : (
        <ol className="flex flex-col overflow-hidden rounded-lg border border-border divide-y divide-border">
          {value.map((name, index) => {
            const profile = profilesByName.get(name);
            const missing = !profile;
            return (
              <li
                key={name}
                data-testid={`fallback-profile-row-${name}`}
                className="flex min-w-0 items-center gap-3 px-3 py-2"
              >
                <span className="w-5 shrink-0 text-center font-mono text-xs text-muted">
                  {index + 1}
                </span>
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="flex min-w-0 items-center gap-2">
                    <span
                      className="truncate text-sm text-contrast"
                      title={name}
                    >
                      {name}
                    </span>
                    {missing ? (
                      <span
                        data-testid={`fallback-profile-missing-${name}`}
                        className="shrink-0 text-xs text-warning"
                      >
                        {t(I18nKey.SETTINGS$FALLBACK_PROFILE_MISSING)}
                      </span>
                    ) : null}
                  </span>
                  {profile?.model ? (
                    <span
                      className="truncate text-xs text-muted"
                      title={profile.model}
                    >
                      {profile.model}
                    </span>
                  ) : null}
                </span>
                <span className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    data-testid={`fallback-profile-up-${name}`}
                    aria-label={t(I18nKey.SETTINGS$FALLBACK_PROFILE_MOVE_UP, {
                      name,
                    })}
                    title={t(I18nKey.SETTINGS$FALLBACK_PROFILE_MOVE_UP, {
                      name,
                    })}
                    disabled={isDisabled || index === 0}
                    onClick={() => move(index, -1)}
                    className={cn(
                      settingsListIconActionButtonClassName,
                      "disabled:cursor-not-allowed disabled:opacity-40",
                    )}
                  >
                    <ArrowUp className="size-3.5" aria-hidden />
                  </button>
                  <button
                    type="button"
                    data-testid={`fallback-profile-down-${name}`}
                    aria-label={t(I18nKey.SETTINGS$FALLBACK_PROFILE_MOVE_DOWN, {
                      name,
                    })}
                    title={t(I18nKey.SETTINGS$FALLBACK_PROFILE_MOVE_DOWN, {
                      name,
                    })}
                    disabled={isDisabled || index === value.length - 1}
                    onClick={() => move(index, 1)}
                    className={cn(
                      settingsListIconActionButtonClassName,
                      "disabled:cursor-not-allowed disabled:opacity-40",
                    )}
                  >
                    <ArrowDown className="size-3.5" aria-hidden />
                  </button>
                  <button
                    type="button"
                    data-testid={`fallback-profile-remove-${name}`}
                    aria-label={`${t(I18nKey.BUTTON$DELETE)} ${name}`}
                    title={`${t(I18nKey.BUTTON$DELETE)} ${name}`}
                    disabled={isDisabled}
                    onClick={() => remove(name)}
                    className={cn(
                      settingsListIconActionButtonClassName,
                      "hover:text-feedback-error disabled:cursor-not-allowed disabled:opacity-40",
                    )}
                  >
                    <X className="size-3.5" aria-hidden />
                  </button>
                </span>
              </li>
            );
          })}
        </ol>
      )}

      {availableProfiles.length > 0 ? (
        <SettingsDropdownInput
          key={addKey}
          testId="fallback-profile-add"
          name="fallback-profile-add"
          label={t(I18nKey.SETTINGS$FALLBACK_PROFILES_ADD)}
          placeholder={t(I18nKey.SETTINGS$FALLBACK_PROFILES_SELECT_PLACEHOLDER)}
          items={availableProfiles.map((profile) => ({
            key: profile.name,
            label: profile.model
              ? `${profile.name} (${profile.model})`
              : profile.name,
          }))}
          selectedKey={null}
          isClearable={false}
          isDisabled={isDisabled}
          onSelectionChange={(key) => {
            if (key == null) return;
            const name = String(key);
            if (!name || value.includes(name) || excludedNames.includes(name)) {
              return;
            }
            onChange([...value, name]);
            setAddKey((current) => current + 1);
          }}
        />
      ) : null}
    </fieldset>
  );
}
