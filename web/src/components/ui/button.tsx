import { cn } from "@/lib/utils";
import { ButtonHTMLAttributes, forwardRef } from "react";

export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "default" | "outline" | "ghost" }>(
  ({ className, variant = "default", ...props }, ref) => (
    <button
      ref={ref}
      className={cn(
        "inline-flex items-center justify-center rounded-md text-sm font-medium h-9 px-4 disabled:opacity-50",
        variant === "default" && "bg-primary text-primary-foreground",
        variant === "outline" && "border border-border bg-background",
        variant === "ghost" && "hover:bg-muted",
        className
      )}
      {...props}
    />
  )
);
Button.displayName = "Button";
