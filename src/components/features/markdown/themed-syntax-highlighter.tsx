import type { ComponentProps } from "react";
import { useColorTheme } from "#/hooks/use-color-theme";
import { getSyntaxHighlighterTheme } from "#/themes/syntax-highlighter-themes";
import { SyntaxHighlighter } from "./syntax-highlighter";

type ThemedSyntaxHighlighterProps = ComponentProps<typeof SyntaxHighlighter> & {
  style?: never;
};

/** The renderer's `style` is a Prism selector palette, not a DOM style object. */
export function ThemedSyntaxHighlighter(props: ThemedSyntaxHighlighterProps) {
  const colorTheme = useColorTheme();
  const syntaxTheme = getSyntaxHighlighterTheme(colorTheme);
  return <SyntaxHighlighter {...props} style={syntaxTheme} />;
}
