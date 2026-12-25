import { useIsMutating, useQueryClient } from "@tanstack/react-query";
import React from "react";
import { Eye, EyeOff } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useCreateSecret } from "#/hooks/mutation/use-create-secret";
import { useUpdateSecret } from "#/hooks/mutation/use-update-secret";
import { SettingsInput } from "../settings-input";
import { cn } from "#/utils/utils";
import { formControlSettingsFieldClassName } from "#/utils/form-control-classes";
import { BrandButton } from "../brand-button";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";
import { OptionalTag } from "../optional-tag";
import type { CustomSecretInput } from "#/api/agent-server-adapter";
import type { SecretRequestDraft } from "#/stores/secret-request-store";
import {
  isSecretNameValid,
  SECRET_NAME_PATTERN_SOURCE,
} from "#/utils/secret-name-validation";

interface SecretFormProps {
  mode: "add" | "edit";
  selectedSecret: string | null;
  onCancel: () => void;
  onSaved?: (secret: CustomSecretInput) => void;
  /** Name to prefill in add mode. */
  defaultName?: string;
  /** Allow replacing only the requested default name, never another saved name. */
  allowReplaceDefaultName?: boolean;
  reservedNames?: readonly string[];
  /** Keep the form open after a failed save so the user can retry. */
  keepOpenOnError?: boolean;
  /**
   * Draft to restore after a remount (a secret-request card the chat remounted
   * across the virtualization threshold). Carries the name, description, value
   * and show toggle, so a rename or a typed description survives too.
   */
  initialDraft?: SecretRequestDraft;
  /** Reports every field edit so the caller can hold the draft across remounts. */
  onDraftChange?: (draft: SecretRequestDraft) => void;
  /**
   * Mutation key for this form's saves, when the caller can remount. The
   * in-flight state is then read with `useIsMutating`, which lives on the
   * mutation cache entry and so still reads "saving" after a remount — a
   * per-form `isPending` would read idle and let a second click double-save.
   */
  mutationKey?: string[];
}

export function SecretForm({
  mode,
  selectedSecret,
  onCancel,
  onSaved,
  defaultName = "",
  keepOpenOnError = false,
  allowReplaceDefaultName = false,
  reservedNames,
  initialDraft,
  onDraftChange,
  mutationKey,
}: SecretFormProps) {
  const queryClient = useQueryClient();
  const { t } = useTranslation("openhands");

  const { data: secrets } = useSearchSecrets();

  const invalidateSecrets = React.useCallback(() => {
    queryClient.invalidateQueries({ queryKey: ["secrets-search"] });
    queryClient.invalidateQueries({ queryKey: ["secrets"] });
  }, [queryClient]);

  // Both the cache refresh and `onSaved` ride the mutation itself rather than a
  // per-call `mutate` callback: the chat can unmount this form while a save is
  // in flight (the virtualized list remounts a secret-request card across the
  // virtualization threshold), and TanStack Query drops per-call callbacks with
  // the unmounted observer — the saved secret would neither reach the waiting
  // agent nor appear in Settings. Invalidate first, so the secrets list is
  // refreshed even when `onSaved` completes a request that dismisses the form.
  const handleSaved = React.useCallback(
    (secret: CustomSecretInput) => {
      invalidateSecrets();
      onSaved?.(secret);
    },
    [invalidateSecrets, onSaved],
  );

  const { mutate: createSecret, isPending: isCreating } = useCreateSecret({
    onSuccess: handleSaved,
    mutationKey,
  });
  const { mutate: updateSecret, isPending: isUpdating } = useUpdateSecret({
    onSuccess: handleSaved,
    mutationKey,
  });
  // When the caller supplies a key the form can remount mid-save, so its own
  // `isPending` belongs to a fresh observer and reads idle; read the cache entry
  // instead so Save stays disabled and a second click cannot double-save.
  const pendingKeyed =
    useIsMutating(mutationKey ? { mutationKey } : { predicate: () => false }) >
    0;
  const isSaving = mutationKey ? pendingKeyed : isCreating || isUpdating;

  const [error, setError] = React.useState<string | null>(null);
  const [name, setName] = React.useState(
    initialDraft?.name ??
      (mode === "edit" && selectedSecret ? selectedSecret : defaultName),
  );
  const [value, setValue] = React.useState(initialDraft?.value ?? "");
  const [showValue, setShowValue] = React.useState(
    initialDraft?.showValue ?? false,
  );
  const [description, setDescription] = React.useState(
    initialDraft?.description ?? "",
  );
  // The draft callback has to carry the latest field values, but the inputs'
  // `onChange` and the toggle read them from the render closure, which can be a
  // render behind. Mirror them in refs updated every render and build the draft
  // from the refs.
  const nameRef = React.useRef(name);
  const descriptionRef = React.useRef(description);
  const valueRef = React.useRef(value);
  const showValueRef = React.useRef(showValue);
  nameRef.current = name;
  descriptionRef.current = description;
  valueRef.current = value;
  showValueRef.current = showValue;
  const valueInputId = React.useId();
  const nameRuleId = React.useId();
  const secretNameRule = t(I18nKey.SETTINGS$SECRET_NAME_PATTERN_TITLE);
  const isNameInvalid = name !== "" && !isSecretNameValid(name);
  const emitDraft = React.useCallback(() => {
    onDraftChange?.({
      name: nameRef.current,
      description: descriptionRef.current,
      value: valueRef.current,
      showValue: showValueRef.current,
    });
  }, [onDraftChange]);

  const secretDescription =
    (mode === "edit" &&
      selectedSecret &&
      secrets
        ?.find((secret) => secret.name === selectedSecret)
        ?.description?.trim()) ||
    "";
  const initialName = mode === "edit" && selectedSecret ? selectedSecret : "";

  React.useEffect(() => {
    setName(
      initialDraft?.name ??
        (mode === "edit" && selectedSecret ? selectedSecret : defaultName),
    );
    setValue(initialDraft?.value ?? "");
    setShowValue(initialDraft?.showValue ?? false);
    setDescription(initialDraft?.description ?? secretDescription);
    setError(null);
    // `initialDraft` is a seed value for a remount, not a live input, so it is
    // intentionally excluded from the deps.
  }, [mode, selectedSecret, secretDescription, defaultName]);

  const closeUnlessKeptOpen = (_data: unknown, error: Error | null) => {
    if (!error || !keepOpenOnError) onCancel();
  };

  const handleCreateSecret = (
    name: string,
    value: string,
    description?: string,
  ) => {
    createSecret(
      { name, value, description },
      { onSettled: closeUnlessKeptOpen },
    );
  };

  const handleEditSecret = (
    secretToEdit: string,
    name: string,
    description?: string,
    value?: string,
  ) => {
    updateSecret(
      { secretToEdit, name, description, value },
      { onSettled: closeUnlessKeptOpen },
    );
  };

  const isReplacingDefaultName =
    mode === "add" &&
    allowReplaceDefaultName &&
    name.trim() === defaultName &&
    secrets.some((secret) => secret.name === defaultName);

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    const trimmedName = name.trim();
    const trimmedValue = value.trim();
    const normalizedDescription = description || undefined;

    if (trimmedName) {
      setError(null);

      if (!isSecretNameValid(name)) {
        return;
      }

      const isNameAlreadyUsed = secrets?.some(
        (secret) =>
          secret.name === trimmedName && secret.name !== selectedSecret,
      );
      if (
        reservedNames?.includes(trimmedName) ||
        (isNameAlreadyUsed && !isReplacingDefaultName)
      ) {
        setError(t(I18nKey.SECRETS$SECRET_ALREADY_EXISTS));
        return;
      }

      if (mode === "add") {
        if (!trimmedValue) {
          setError(t(I18nKey.SECRETS$SECRET_VALUE_REQUIRED));
          return;
        }

        handleCreateSecret(trimmedName, trimmedValue, normalizedDescription);
      } else if (mode === "edit" && selectedSecret) {
        // Blank value means "keep the existing secret"; only send a value when
        // the user typed a replacement (#16134).
        handleEditSecret(
          selectedSecret,
          trimmedName,
          normalizedDescription,
          trimmedValue || undefined,
        );
      }
    }
  };

  const formTestId = mode === "add" ? "add-secret-form" : "edit-secret-form";
  const isEditDirty =
    mode === "edit" &&
    (name.trim() !== initialName.trim() ||
      description !== secretDescription ||
      value.trim() !== "");
  const isSubmitDisabled =
    isNameInvalid ||
    (mode === "add"
      ? !name.trim() || !value.trim()
      : mode === "edit"
        ? !isEditDirty
        : false);

  return (
    <form
      data-testid={formTestId}
      onSubmit={handleSubmit}
      className="flex flex-col items-start gap-6"
    >
      <SettingsInput
        testId="name-input"
        name="secret-name"
        type="text"
        label={t(I18nKey.SETTINGS$NAME)}
        className="w-full min-w-0"
        required
        value={name}
        onChange={(next) => {
          nameRef.current = next;
          setName(next);
          emitDraft();
        }}
        placeholder={t(I18nKey.SECRETS$API_KEY_EXAMPLE)}
        pattern={SECRET_NAME_PATTERN_SOURCE}
        title={secretNameRule}
        ariaDescribedBy={nameRuleId}
        ariaInvalid={isNameInvalid}
        inputClassName={isNameInvalid ? "border-danger" : undefined}
      />
      <p
        id={nameRuleId}
        data-testid="name-input-rule"
        className={cn(
          "text-xs -mt-4",
          isNameInvalid ? "text-danger" : "text-muted",
        )}
      >
        {secretNameRule}
      </p>
      {error && <p className="text-danger text-sm">{error}</p>}

      <div className="flex flex-col gap-2.5 w-full min-w-0">
        <label htmlFor={valueInputId} className="text-sm">
          {mode === "add"
            ? t(I18nKey.FORM$VALUE)
            : t(I18nKey.SECRETS$SECRET_VALUE_LEAVE_BLANK)}
        </label>
        <div className="flex items-center gap-2">
          <input
            id={valueInputId}
            data-testid="value-input"
            name="secret-value"
            type={showValue ? "text" : "password"}
            autoComplete="new-password"
            required={mode === "add"}
            value={value}
            onChange={(event) => {
              const next = event.currentTarget.value;
              valueRef.current = next;
              setValue(next);
              emitDraft();
            }}
            className={cn(
              formControlSettingsFieldClassName,
              "disabled:bg-surface-raised disabled:border-border-subtle disabled:cursor-not-allowed",
            )}
          />
          <BrandButton
            type="button"
            variant="secondary"
            ariaLabel={t(
              showValue
                ? I18nKey.SECRETS$HIDE_VALUE
                : I18nKey.SECRETS$SHOW_VALUE,
            )}
            isDisabled={isSaving}
            onClick={() => {
              const next = !showValueRef.current;
              showValueRef.current = next;
              setShowValue(next);
              emitDraft();
            }}
          >
            {showValue ? (
              <EyeOff size={16} aria-hidden="true" />
            ) : (
              <Eye size={16} aria-hidden="true" />
            )}
          </BrandButton>
        </div>
      </div>

      <label className="flex flex-col gap-2.5 w-full min-w-0">
        <div className="flex items-center gap-2">
          <span className="text-sm">{t(I18nKey.FORM$DESCRIPTION)}</span>
          <OptionalTag />
        </div>
        <input
          data-testid="description-input"
          name="secret-description"
          value={description}
          onChange={(event) => {
            const next = event.currentTarget.value;
            descriptionRef.current = next;
            setDescription(next);
            emitDraft();
          }}
          className={cn(
            formControlSettingsFieldClassName,
            "disabled:bg-surface-raised disabled:border-border-subtle",
          )}
        />
      </label>

      <div data-dialog-actions="" className="flex items-center gap-4">
        <BrandButton
          testId="cancel-button"
          type="button"
          variant="secondary"
          onClick={onCancel}
          isDisabled={isSaving}
        >
          {t(I18nKey.BUTTON$CANCEL)}
        </BrandButton>
        <BrandButton
          testId="submit-button"
          type="submit"
          variant="primary"
          isDisabled={isSubmitDisabled || isSaving}
        >
          {mode === "add" &&
            t(
              isReplacingDefaultName
                ? I18nKey.SECRETS$EDIT_SECRET
                : I18nKey.SECRETS$ADD_SECRET,
            )}
          {mode === "edit" && t(I18nKey.SECRETS$EDIT_SECRET)}
        </BrandButton>
      </div>
    </form>
  );
}
