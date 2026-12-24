import type React from "react";
import { useRef } from "react";
import { motion, useMotionTemplate, useMotionValue, useReducedMotion } from "motion/react";

import { BorderBeam } from "@/components/ui/border-beam";
import { cn } from "@/lib/utils";

export type BeamTone = "confident" | "uncertain" | "ood" | "cobalt" | "none";

interface SpotlightBorderCardProps {
  children: React.ReactNode;
  className?: string;
  tone?: BeamTone;
  beamDurationSec?: number;
  "data-testid"?: string;
}

const TONE_TOKENS: Record<
  Exclude<BeamTone, "none">,
  { from: string; to: string; spotlight: string }
> = {
  confident: {
    from: "var(--status-confident)",
    to: "var(--trace-effnet)",
    spotlight: "color-mix(in oklch, var(--status-confident) 11%, transparent)",
  },
  uncertain: {
    from: "var(--status-uncertain)",
    to: "var(--primary)",
    spotlight: "color-mix(in oklch, var(--status-uncertain) 11%, transparent)",
  },
  ood: {
    from: "var(--status-ood)",
    to: "var(--status-uncertain)",
    spotlight: "color-mix(in oklch, var(--status-ood) 11%, transparent)",
  },
  cobalt: {
    from: "var(--primary)",
    to: "var(--trace-dinov2)",
    spotlight: "color-mix(in oklch, var(--primary) 10%, transparent)",
  },
};

export function SpotlightBorderCard({
  children,
  className = "",
  tone = "cobalt",
  beamDurationSec = 7,
  "data-testid": testId,
}: SpotlightBorderCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const mouseX = useMotionValue(-200);
  const mouseY = useMotionValue(-200);
  const prefersReducedMotion = useReducedMotion() ?? false;

  const colors = tone === "none" ? null : TONE_TOKENS[tone];

  const spotlightBg = useMotionTemplate`radial-gradient(340px circle at ${mouseX}px ${mouseY}px, ${
    colors?.spotlight ?? "color-mix(in oklch, var(--primary) 8%, transparent)"
  }, transparent 75%)`;

  function handleMouseMove(e: React.MouseEvent<HTMLDivElement>) {
    const rect = cardRef.current?.getBoundingClientRect();
    if (!rect) return;
    mouseX.set(e.clientX - rect.left);
    mouseY.set(e.clientY - rect.top);
  }

  return (
    <section
      ref={cardRef}
      data-testid={testId}
      onMouseMove={handleMouseMove}
      onMouseLeave={() => {
        mouseX.set(-200);
        mouseY.set(-200);
      }}
      className={cn(
        "group relative overflow-hidden rounded-xl border border-border-hairline bg-card shadow-card",
        className,
      )}
    >
      {colors && !prefersReducedMotion && (
        <BorderBeam
          size={84}
          duration={beamDurationSec}
          colorFrom={colors.from}
          colorTo={colors.to}
          borderWidth={1}
          className="hidden dark:block"
        />
      )}

      <motion.div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-300 dark:group-hover:opacity-100"
        style={{ background: spotlightBg }}
      />

      <div className="relative z-10">{children}</div>
    </section>
  );
}
