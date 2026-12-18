import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "#/utils/utils";

const typographyVariants = cva("", {
  variants: {
    variant: {
      h1: "text-title text-contrast font-medium leading-5",
      h2: "text-xl font-medium leading-6 tracking-heading text-contrast",
      h3: "text-sm font-medium text-text-tertiary",
      span: "text-sm font-normal text-contrast leading-5.5",
      p: "text-sm font-normal text-contrast leading-5.5",
      codeBlock:
        "font-mono text-sm leading-relaxed text-text-tertiary whitespace-pre-wrap",
    },
  },
  defaultVariants: {
    variant: "h1",
  },
});

// Empty defaults retain each semantic variant's existing metrics, including
// CodeBlock's inherited weight and its independent monospace/relaxed defaults.
const bodyAppearanceVariants = cva("", {
  variants: {
    size: {
      default: "",
      "3xs": "text-3xs",
      "2xs": "text-2xs",
      xs: "text-xs",
      sm: "text-sm",
      base: "text-base",
      menuCaption: "menu-caption-text",
      menuDetail: "menu-detail-text",
    },
    weight: {
      default: "",
      normal: "font-normal",
      medium: "font-medium",
      semibold: "font-semibold",
      bold: "font-bold",
    },
    family: { default: "", mono: "font-mono" },
    leading: {
      default: "",
      "4": "leading-4",
      "5": "leading-5",
      normal: "leading-normal",
      relaxed: "leading-relaxed",
    },
    tracking: {
      default: "",
      metadata: "tracking-metadata",
      label: "tracking-label",
      wide: "tracking-wide",
    },
    casing: { default: "", uppercase: "uppercase", normal: "normal-case" },
    fontStyle: { default: "", normal: "not-italic", italic: "italic" },
  },
});

interface TypographyBaseProps extends VariantProps<typeof typographyVariants> {
  className?: string;
  testId?: string;
  children: React.ReactNode;
}

type TypographyProps = TypographyBaseProps &
  VariantProps<typeof bodyAppearanceVariants>;
type BodyProps = Omit<TypographyProps, "variant">;

const h1AppearanceVariants = cva("", {
  variants: {
    size: {
      default: "",
      compact: "text-2xl",
    },
    leading: {
      default: "",
      normal: "leading-normal",
    },
  },
});

type H1Props = Omit<TypographyBaseProps, "variant"> &
  VariantProps<typeof h1AppearanceVariants>;

export function Typography({
  variant,
  className,
  testId,
  children,
  size,
  weight,
  family,
  leading,
  tracking,
  casing,
  fontStyle,
}: TypographyProps) {
  const Tag = variant as keyof React.JSX.IntrinsicElements;

  return (
    <Tag
      data-testid={testId}
      className={cn(
        typographyVariants({ variant }),
        bodyAppearanceVariants({
          size,
          weight,
          family,
          leading,
          tracking,
          casing,
          fontStyle,
        }),
        className,
      )}
    >
      {children}
    </Tag>
  );
}

// Export individual heading components for convenience
export function H1({ size, leading, className, testId, children }: H1Props) {
  return (
    <Typography
      variant="h1"
      className={cn(h1AppearanceVariants({ size, leading }), className)}
      testId={testId}
    >
      {children}
    </Typography>
  );
}

export function H2({
  className,
  testId,
  children,
}: Omit<TypographyBaseProps, "variant">) {
  return (
    <Typography variant="h2" className={className} testId={testId}>
      {children}
    </Typography>
  );
}

export function H3({
  className,
  testId,
  children,
}: Omit<TypographyBaseProps, "variant">) {
  return (
    <Typography variant="h3" className={className} testId={testId}>
      {children}
    </Typography>
  );
}

export function Text({
  className,
  testId,
  children,
  ...appearance
}: BodyProps) {
  return (
    <Typography
      variant="span"
      {...appearance}
      className={className}
      testId={testId}
    >
      {children}
    </Typography>
  );
}

export function CodeBlock({
  className,
  testId,
  children,
  ...appearance
}: BodyProps) {
  return (
    <Typography
      variant="codeBlock"
      {...appearance}
      className={className}
      testId={testId}
    >
      {children}
    </Typography>
  );
}

export function Paragraph({
  className,
  testId,
  children,
  ...appearance
}: BodyProps) {
  return (
    <Typography
      variant="p"
      {...appearance}
      className={className}
      testId={testId}
    >
      {children}
    </Typography>
  );
}

// Attach components to Typography for the expected API
Typography.H1 = H1;
Typography.H2 = H2;
Typography.H3 = H3;
Typography.Text = Text;
Typography.CodeBlock = CodeBlock;
Typography.Paragraph = Paragraph;
