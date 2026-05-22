import { cn } from "@/lib/utils";
import { InputHTMLAttributes, forwardRef } from "react";

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(
  ({ className, ...props }, ref) => (
    <input ref={ref} className={cn("flex h-9 w-full rounded-md border border-border bg-background px-3 text-sm", className)} {...props} />
  )
);
Input.displayName = "Input";
