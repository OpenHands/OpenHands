import { createContext } from "react";

/**
 * Dialogs opened under a `true` provider fill a phone screen, with the action
 * row they mark `data-dialog-actions` docked at the bottom. The layout is the
 * `phone-full-dialog` utility; wider screens are unaffected.
 */
export const PhoneFullDialogContext = createContext(false);
