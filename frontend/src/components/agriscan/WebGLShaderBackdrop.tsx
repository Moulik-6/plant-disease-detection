import { DotOrbit } from "@paper-design/shaders-react";
import { useReducedMotion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";

import { PanelErrorBoundary } from "./PanelErrorBoundary";

interface Props {
  active?: boolean;
  className?: string;
}

interface PaletteHex {
  back: string;
  dots: [string, string, string];
}

const FALLBACK_DARK: PaletteHex = {
  back: "#1b2229",
  dots: ["#4f9cf9", "#8da1b5", "#46b978"],
};

const FALLBACK_LIGHT: PaletteHex = {
  back: "#f4f6f5",
  dots: ["#0b4f9c", "#4a5c70", "#1e6b3a"],
};

function isJsdom(): boolean {
  return typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent);
}

function cssColorToHex(cssVar: string, fallback: string): string {
  if (typeof document === "undefined" || typeof window === "undefined" || isJsdom()) return fallback;
  try {
    const raw = getComputedStyle(document.documentElement).getPropertyValue(cssVar).trim();
    if (!raw) return fallback;
    if (raw.startsWith("#") || raw.startsWith("rgb") || raw.startsWith("hsl")) return raw;

    const canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 1;
    const ctx = canvas.getContext("2d");
    if (!ctx) return fallback;
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = raw;
    ctx.fillRect(0, 0, 1, 1);
    const data = ctx.getImageData(0, 0, 1, 1).data;
    const toHex = (n: number) => n.toString(16).padStart(2, "0");
    return `#${toHex(data[0] ?? 0)}${toHex(data[1] ?? 0)}${toHex(data[2] ?? 0)}`;
  } catch {
    return fallback;
  }
}

function detectWebGL(): boolean {
  if (typeof document === "undefined" || isJsdom()) return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

function ShaderSurface({ active = false, className = "" }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const prefersReducedMotion = useReducedMotion() ?? false;
  const [isVisible, setIsVisible] = useState(true);
  const [tabHidden, setTabHidden] = useState(
    () => typeof document !== "undefined" && document.visibilityState === "hidden",
  );
  const [isDark, setIsDark] = useState(
    () => typeof document !== "undefined" && document.documentElement.classList.contains("dark"),
  );
  const [hasWebGL] = useState<boolean>(() => detectWebGL());

  useEffect(() => {
    if (typeof document === "undefined") return;
    const onVisibility = () => setTabHidden(document.visibilityState === "hidden");
    document.addEventListener("visibilitychange", onVisibility);

    const observer = new MutationObserver(() => {
      setIsDark(document.documentElement.classList.contains("dark"));
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme"] });

    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      observer.disconnect();
    };
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        const first = entries[0];
        if (first) setIsVisible(first.isIntersecting);
      },
      { threshold: 0.05 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const palette = useMemo<PaletteHex>(() => {
    const base = isDark ? FALLBACK_DARK : FALLBACK_LIGHT;
    return {
      back: cssColorToHex("--surface-low", base.back),
      dots: [
        cssColorToHex("--trace-effnet", base.dots[0]),
        cssColorToHex("--trace-dinov2", base.dots[1]),
        cssColorToHex("--trace-bioclip", base.dots[2]),
      ],
    };
  }, [isDark]);

  const effectiveSpeed = active && isVisible && !tabHidden && !prefersReducedMotion ? 0.3 : 0;

  return (
    <div ref={containerRef} aria-hidden="true" className={`pointer-events-none absolute inset-0 overflow-hidden ${className}`}>
      {hasWebGL ? (
        <DotOrbit
          width="100%"
          height="100%"
          colorBack={palette.back}
          colors={palette.dots}
          size={0.14}
          sizeRange={0.2}
          spreading={0.18}
          stepsPerColor={1}
          speed={effectiveSpeed}
          minPixelRatio={1}
          maxPixelCount={960 * 540}
          className="h-full w-full opacity-35 dark:opacity-25"
        />
      ) : (
        <div className="bg-optical-draft h-full w-full opacity-55" />
      )}
    </div>
  );
}

export function WebGLShaderBackdrop({ active = false, className = "" }: Props) {
  return (
    <PanelErrorBoundary
      fallback={<div aria-hidden="true" className={`bg-optical-draft pointer-events-none absolute inset-0 opacity-50 ${className}`} />}
    >
      <ShaderSurface active={active} className={className} />
    </PanelErrorBoundary>
  );
}
