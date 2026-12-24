import "@xyflow/react/dist/style.css";

import {
  BaseEdge,
  Handle,
  Position,
  ReactFlow,
  getBezierPath,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from "@xyflow/react";
import {
  Activity,
  Camera,
  CheckCircle2,
  Cpu,
  Eye,
  GitMerge,
  Layers,
  Leaf,
  ShieldAlert,
  ShieldCheck,
  Sprout,
  UserCheck,
  XCircle,
} from "lucide-react";
import { useReducedMotion } from "motion/react";
import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { getDisplayLatencyMs, type Diagnosis, type HealthResponse } from "@/lib/agriscan-api";
import type { T } from "@/lib/i18n";

const LazyWebGLShaderBackdrop = lazy(() =>
  import("./WebGLShaderBackdrop").then((mod) => ({ default: mod.WebGLShaderBackdrop })),
);

export type SimulationScenario = "live" | "confident" | "blurry" | "non_plant" | "ood";

type NodeTone = "neutral" | "cobalt" | "effnet" | "dinov2" | "bioclip" | "confident" | "uncertain" | "ood";
type NodeStatus = "active" | "pass" | "reject" | "idle";

interface ArchNodeData extends Record<string, unknown> {
  code: string;
  title: string;
  subtitle: string;
  tone: NodeTone;
  status: NodeStatus;
  selected: boolean;
  iconKey:
    | "tensor"
    | "quality"
    | "retake"
    | "plant"
    | "nonplant"
    | "effnet"
    | "dinov2"
    | "bioclip"
    | "fusion"
    | "ood"
    | "kvk"
    | "ipm";
  timingText?: string;
}

interface ArchEdgeData extends Record<string, unknown> {
  active: boolean;
  pulsing: boolean;
  strokeColor: string;
  branch?: boolean;
}

type ArchNode = Node<ArchNodeData, "archNode">;
type ArchEdge = Edge<ArchEdgeData, "animatedBezier">;

const TONE_CLASSES: Record<NodeTone, { border: string; bg: string; tag: string; icon: string; dot?: string }> = {
  neutral: {
    border: "border-border-hairline",
    bg: "bg-card",
    tag: "bg-surface-low text-muted-foreground",
    icon: "text-muted-foreground",
  },
  cobalt: {
    border: "border-primary/70",
    bg: "bg-card",
    tag: "bg-accent text-accent-foreground",
    icon: "text-primary",
  },
  effnet: {
    border: "border-border-hairline",
    bg: "bg-card",
    tag: "bg-surface-low text-foreground",
    icon: "text-primary",
    dot: "bg-trace-effnet",
  },
  dinov2: {
    border: "border-border-hairline",
    bg: "bg-card",
    tag: "bg-surface-low text-foreground",
    icon: "text-primary",
    dot: "bg-trace-dinov2",
  },
  bioclip: {
    border: "border-border-hairline",
    bg: "bg-card",
    tag: "bg-surface-low text-foreground",
    icon: "text-primary",
    dot: "bg-trace-bioclip",
  },
  confident: {
    border: "border-status-confident",
    bg: "bg-card",
    tag: "bg-status-confident-surface text-status-confident-ink",
    icon: "text-status-confident-ink",
  },
  uncertain: {
    border: "border-status-uncertain",
    bg: "bg-card",
    tag: "bg-status-uncertain-surface text-status-uncertain-ink",
    icon: "text-status-uncertain-ink",
  },
  ood: {
    border: "border-status-ood",
    bg: "bg-card",
    tag: "bg-status-ood-surface text-status-ood-ink",
    icon: "text-status-ood-ink",
  },
};

const NODE_ICONS = {
  tensor: Layers,
  quality: Eye,
  retake: Camera,
  plant: Leaf,
  nonplant: ShieldAlert,
  effnet: Cpu,
  dinov2: Activity,
  bioclip: Sprout,
  fusion: GitMerge,
  ood: ShieldCheck,
  kvk: UserCheck,
  ipm: CheckCircle2,
} as const;

function ArchCustomNode({ data }: NodeProps<ArchNode>) {
  const styles = TONE_CLASSES[data.tone];
  const Icon = NODE_ICONS[data.iconKey];
  const isDimmed = data.status === "idle";
  const activeOutline =
    !isDimmed && (data.tone === "effnet" || data.tone === "dinov2" || data.tone === "bioclip")
      ? "border-primary"
      : styles.border;

  return (
    <div
      className={`relative min-w-[140px] max-w-[156px] rounded-lg border px-2.5 py-2 text-left shadow-card transition-opacity ${
        activeOutline
      } ${styles.bg} ${data.selected ? "ring-2 ring-ring ring-offset-1 ring-offset-background" : ""} ${
        isDimmed ? "opacity-45" : "opacity-100"
      }`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!h-2 !w-2 !border !border-card !bg-primary"
      />
      <Handle
        type="target"
        id="top"
        position={Position.Top}
        className="!h-2 !w-2 !border !border-card !bg-border"
      />
      <div className="flex items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1.5 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold tracking-wide ${styles.tag}`}>
          {styles.dot && <span className={`h-1.5 w-1.5 rounded-full ${styles.dot}`} aria-hidden="true" />}
          {data.code}
        </span>
        <div className="flex items-center gap-1">
          {data.status === "reject" && <XCircle className="h-3.5 w-3.5 text-status-ood-ink" strokeWidth={1.5} />}
          {data.status === "pass" && <CheckCircle2 className="h-3.5 w-3.5 text-status-confident-ink" strokeWidth={1.5} />}
          <Icon className={`h-3.5 w-3.5 ${styles.icon}`} strokeWidth={1.5} />
        </div>
      </div>
      <p className="mt-1.5 truncate text-xs font-semibold leading-snug text-foreground">{data.title}</p>
      <p className="mt-0.5 truncate font-mono text-[10px] text-muted-foreground">
        {data.timingText ? `${data.subtitle} · ${data.timingText}` : data.subtitle}
      </p>
      <Handle
        type="source"
        position={Position.Right}
        className="!h-2 !w-2 !border !border-card !bg-primary"
      />
      <Handle
        type="source"
        id="bottom"
        position={Position.Bottom}
        className="!h-2 !w-2 !border !border-card !bg-border"
      />
    </div>
  );
}

function AnimatedSVGEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
}: EdgeProps<ArchEdge>) {
  const prefersReducedMotion = useReducedMotion() ?? false;
  const [edgePath] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  });

  const active = Boolean(data?.active);
  const pulsing = Boolean(data?.pulsing) && !prefersReducedMotion;
  const strokeColor = data?.strokeColor ?? "var(--border)";

  return (
    <>
      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: active ? strokeColor : "var(--border-hairline)",
          strokeWidth: active ? 2.25 : 1.15,
          strokeDasharray: data?.branch && !active ? "4 4" : undefined,
          opacity: active ? 1 : 0.35,
        }}
      />
      {pulsing && (
        <circle r="3.5" fill={strokeColor}>
          <animateMotion dur="1.7s" repeatCount="indefinite" path={edgePath} />
        </circle>
      )}
    </>
  );
}

// Module-level constants so React Flow never unmounts/remounts node or edge subtrees
const NODE_TYPES = { archNode: ArchCustomNode };
const EDGE_TYPES = { animatedBezier: AnimatedSVGEdge };

interface NodeMeta {
  id: string;
  code: string;
  titleKey?: keyof T;
  fallbackTitle: string;
  quantization: string;
  rule: string;
  fallback: string;
}

const NODE_SPECS: Record<string, NodeMeta> = {
  tensor: {
    id: "tensor",
    code: "IN",
    titleKey: "nodeTensor",
    fallbackTitle: "Leaf Tensor",
    quantization: "RGB EXIF-normalized · Crop CenterCrop",
    rule: "Validates JPEG/PNG/WEBP decode (<= 5 MB, <= 25 MP) before pipeline dispatch.",
    fallback: "Returns HTTP 400/413 with clear file validation error.",
  },
  quality: {
    id: "quality",
    code: "G1",
    titleKey: "stageQuality",
    fallbackTitle: "Quality Gate",
    quantization: "160px Grayscale · Laplacian + Luma",
    rule: "Luma 35–242, Laplacian >= 3.0, clipping ratio <= 0.60/0.70.",
    fallback: "Branches to Retake Photo coaching card without charging ensemble compute.",
  },
  retake: {
    id: "retake",
    code: "RET",
    titleKey: "nodeRetake",
    fallbackTitle: "Retake Photo",
    quantization: "Pre-inference Gate 1 Exit",
    rule: "Triggered by image_too_dark, image_overexposed, or image_too_blurry.",
    fallback: "Presents localized recapture tip in EN / TE / HI.",
  },
  plant: {
    id: "plant",
    code: "G2",
    titleKey: "stagePlant",
    fallbackTitle: "Plant Gate",
    quantization: "160px HSV + ExG + Flat-UI Check",
    rule: "Foliage ratio >= 5%, ExG >= 0.08, texture variance >= 0.02.",
    fallback: "Branches to Non-Plant Reject for documents, screenshots, or soil.",
  },
  nonplant: {
    id: "nonplant",
    code: "REJ",
    titleKey: "nodeNonPlant",
    fallbackTitle: "Non-Plant Reject",
    quantization: "Pre-inference Gate 2 Exit",
    rule: "Triggered by flat_or_blank_image, document_or_achromatic_image, or insufficient_foliage.",
    fallback: "Protects user from spurious disease predictions on non-leaf inputs.",
  },
  effnet: {
    id: "effnet",
    code: "CNN",
    fallbackTitle: "EffNetV2-S",
    quantization: "384px · FP32 ONNX · w=0.3333",
    rule: "High-frequency texture & lesion border spatial extractor (ImageNet norm).",
    fallback: "Fuses with ViT + VLM branches in geometric probability space.",
  },
  dinov2: {
    id: "dinov2",
    code: "ViT",
    fallbackTitle: "DINOv2 ViT-B/14",
    quantization: "392px · INT8 ONNX · w=0.3333",
    rule: "Self-supervised structural morphology backbone (85.16% solo field Top-1).",
    fallback: "Provides scale-invariant canopy and leaf venation representation.",
  },
  bioclip: {
    id: "bioclip",
    code: "VLM",
    fallbackTitle: "BioCLIP 2 ViT-L/14",
    quantization: "224px · INT8 ONNX · w=0.3334",
    rule: "Biological taxonomy prior across 102 crop-condition concepts (CLIP norm).",
    fallback: "Anchors rare species & cross-crop differential disambiguation.",
  },
  fusion: {
    id: "fusion",
    code: "FUS",
    titleKey: "nodeFusion",
    fallbackTitle: "Geo-Mean Fusion (1/3)",
    quantization: "102-Class · 27-Crop Logit Fusion",
    rule: "Equal-weight geometric probability fusion + optional crop sum ambiguity guardrail.",
    fallback: "Prompts Confirm Crop when candidate crop sums compete closely.",
  },
  ood: {
    id: "ood",
    code: "OOD",
    titleKey: "stageOod",
    fallbackTitle: "Neg-Entropy OOD",
    quantization: "−H(p) >= -2.1796 · 0.8671 AUROC",
    rule: "Passes in-distribution when linear mean negative entropy −H(p) >= -2.1796.",
    fallback: "Scores < -2.1796 route to KVK Escalation & suppress chemical guidance.",
  },
  kvk: {
    id: "kvk",
    code: "KVK",
    titleKey: "nodeKvk",
    fallbackTitle: "KVK Escalation",
    quantization: "Agronomist Scouting Packet",
    rule: "Activated on uncertain confidence or OOD rejection (−H < -2.1796).",
    fallback: "Generates copy/share/print packet with Top-3 differentials and GPS context.",
  },
  ipm: {
    id: "ipm",
    code: "IPM",
    titleKey: "stageAdvisory",
    fallbackTitle: "IPM Advisory",
    quantization: "102 Cards · EN / TE / HI · Zero Brands",
    rule: "Pairs HSV/ExG severity proxy with cultural, organic, and active-ingredient IPM.",
    fallback: "Never displays chemical brand names or dosage rates.",
  },
};

function resolveScenarioFromDiagnosis(d: Diagnosis): Exclude<SimulationScenario, "live"> {
  if (d.status === "poor_quality") return "blurry";
  if (d.status === "not_a_plant") return "non_plant";
  if (d.tier === "not_recognised" || d.tier === "uncertain") return "ood";
  return "confident";
}

function getScenarioOodScore(scenario: Exclude<SimulationScenario, "live">, d?: Diagnosis | null): number | null {
  if (d && d.oodScore != null) return d.oodScore;
  switch (scenario) {
    case "confident":
      return -0.34;
    case "ood":
      return -2.84;
    default:
      return null;
  }
}

export function PipelineArchitectureCanvas({
  t,
  diagnosis,
  health,
  scanning = false,
}: {
  t: T;
  diagnosis?: Diagnosis | null;
  health?: HealthResponse | null;
  scanning?: boolean;
}) {
  const [scenario, setScenario] = useState<SimulationScenario>(diagnosis ? "live" : "confident");
  const [selectedNodeId, setSelectedNodeId] = useState<string>("ood");
  const [containerReady, setContainerReady] = useState(
    () => typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent),
  );
  const flowWrapperRef = useRef<HTMLDivElement>(null);
  const rfInstanceRef = useRef<ReactFlowInstance<ArchNode, ArchEdge> | null>(null);

  const fitGraph = useCallback(() => {
    rfInstanceRef.current?.fitView({ padding: 0.14, duration: 180 });
  }, []);

  useEffect(() => {
    if (diagnosis) {
      setScenario("live");
      if (diagnosis.status === "poor_quality") setSelectedNodeId("retake");
      else if (diagnosis.status === "not_a_plant") setSelectedNodeId("nonplant");
      else if (diagnosis.tier === "not_recognised") setSelectedNodeId("kvk");
      else setSelectedNodeId("ood");
    }
  }, [diagnosis]);

  useEffect(() => {
    const el = flowWrapperRef.current;
    if (!el) return;
    if (el.clientWidth > 0 && el.clientHeight > 0) {
      setContainerReady(true);
    }
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 0 && rect.height > 0) {
        setContainerReady(true);
        rfInstanceRef.current?.fitView({ padding: 0.14 });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const effectiveScenario: Exclude<SimulationScenario, "live"> = useMemo(() => {
    if (scenario === "live") {
      return diagnosis ? resolveScenarioFromDiagnosis(diagnosis) : "confident";
    }
    return scenario;
  }, [scenario, diagnosis]);

  const loadedModelNames = health?.modelNames.length
    ? health.modelNames
    : ["effnetv2_s_fp32", "dinov2_vitb14_int8", "bioclip2_vitl14_int8"];
  const oodThreshold =
    diagnosis?.oodThreshold ??
    health?.calibration?.oodThreshold ??
    health?.calibration?.oodNegEntropyThreshold ??
    -2.179649;
  const liveOodScore =
    scenario === "live" && diagnosis ? (diagnosis.oodScore ?? null) : getScenarioOodScore(effectiveScenario, null);

  const { nodes, edges } = useMemo<{ nodes: ArchNode[]; edges: ArchEdge[] }>(() => {
    const reachedPlant = effectiveScenario !== "blurry";
    const reachedEnsemble = effectiveScenario === "confident" || effectiveScenario === "ood";
    const isOodBranch = effectiveScenario === "ood";
    const isConfident = effectiveScenario === "confident";
    const isPulsing = scanning || scenario !== "live" || Boolean(diagnosis);

    const statusOf = (id: string): NodeStatus => {
      if (scanning) {
        if (["tensor", "quality", "plant", "effnet", "dinov2", "bioclip", "fusion", "ood"].includes(id)) {
          return "active";
        }
        return "idle";
      }
      if (id === "tensor") return "pass";
      if (id === "quality") return effectiveScenario === "blurry" ? "reject" : "pass";
      if (id === "retake") return effectiveScenario === "blurry" ? "reject" : "idle";
      if (id === "plant") {
        if (!reachedPlant) return "idle";
        return effectiveScenario === "non_plant" ? "reject" : "pass";
      }
      if (id === "nonplant") return effectiveScenario === "non_plant" ? "reject" : "idle";
      if (["effnet", "dinov2", "bioclip", "fusion"].includes(id)) {
        return reachedEnsemble ? "pass" : "idle";
      }
      if (id === "ood") {
        if (!reachedEnsemble) return "idle";
        return isOodBranch ? "reject" : "pass";
      }
      if (id === "kvk") return isOodBranch ? "reject" : "idle";
      if (id === "ipm") return isConfident ? "pass" : "idle";
      return "idle";
    };

    const latencyBadge =
      scenario === "live" && diagnosis ? `${getDisplayLatencyMs(diagnosis)}ms` : undefined;

    const builtNodes: ArchNode[] = [
      {
        id: "tensor",
        type: "archNode",
        position: { x: 0, y: 108 },
        data: {
          code: "IN",
          title: t.nodeTensor,
          subtitle: "RGB · 5MB / 25MP",
          tone: "cobalt",
          status: statusOf("tensor"),
          selected: selectedNodeId === "tensor",
          iconKey: "tensor",
        },
      },
      {
        id: "quality",
        type: "archNode",
        position: { x: 180, y: 108 },
        data: {
          code: "01",
          title: t.stageQuality,
          subtitle: "Blur · Luma · Glare",
          tone: effectiveScenario === "blurry" ? "ood" : "cobalt",
          status: statusOf("quality"),
          selected: selectedNodeId === "quality",
          iconKey: "quality",
        },
      },
      {
        id: "retake",
        type: "archNode",
        position: { x: 180, y: 230 },
        data: {
          code: "EXIT",
          title: t.nodeRetake,
          subtitle: "Gate 1 Coaching",
          tone: "uncertain",
          status: statusOf("retake"),
          selected: selectedNodeId === "retake",
          iconKey: "retake",
        },
      },
      {
        id: "plant",
        type: "archNode",
        position: { x: 360, y: 108 },
        data: {
          code: "02",
          title: t.stagePlant,
          subtitle: "HSV + ExG + Texture",
          tone: effectiveScenario === "non_plant" ? "ood" : "cobalt",
          status: statusOf("plant"),
          selected: selectedNodeId === "plant",
          iconKey: "plant",
        },
      },
      {
        id: "nonplant",
        type: "archNode",
        position: { x: 360, y: 230 },
        data: {
          code: "EXIT",
          title: t.nodeNonPlant,
          subtitle: "Non-Leaf Guard",
          tone: "ood",
          status: statusOf("nonplant"),
          selected: selectedNodeId === "nonplant",
          iconKey: "nonplant",
        },
      },
      {
        id: "effnet",
        type: "archNode",
        position: { x: 550, y: 10 },
        data: {
          code: "CNN",
          title: "EffNetV2-S",
          subtitle: "384px FP32",
          tone: "effnet",
          status: statusOf("effnet"),
          selected: selectedNodeId === "effnet",
          iconKey: "effnet",
          ...(latencyBadge && reachedEnsemble ? { timingText: latencyBadge } : {}),
        },
      },
      {
        id: "dinov2",
        type: "archNode",
        position: { x: 550, y: 108 },
        data: {
          code: "ViT",
          title: "DINOv2 ViT-B/14",
          subtitle: "392px INT8",
          tone: "dinov2",
          status: statusOf("dinov2"),
          selected: selectedNodeId === "dinov2",
          iconKey: "dinov2",
          ...(latencyBadge && reachedEnsemble ? { timingText: latencyBadge } : {}),
        },
      },
      {
        id: "bioclip",
        type: "archNode",
        position: { x: 550, y: 206 },
        data: {
          code: "VLM",
          title: "BioCLIP 2 ViT-L/14",
          subtitle: "224px INT8",
          tone: "bioclip",
          status: statusOf("bioclip"),
          selected: selectedNodeId === "bioclip",
          iconKey: "bioclip",
          ...(latencyBadge && reachedEnsemble ? { timingText: latencyBadge } : {}),
        },
      },
      {
        id: "fusion",
        type: "archNode",
        position: { x: 745, y: 108 },
        data: {
          code: "FUS",
          title: t.nodeFusion,
          subtitle: "102 Classes · 27 Crops",
          tone: "cobalt",
          status: statusOf("fusion"),
          selected: selectedNodeId === "fusion",
          iconKey: "fusion",
        },
      },
      {
        id: "ood",
        type: "archNode",
        position: { x: 935, y: 108 },
        data: {
          code: "OOD",
          title: t.stageOod,
          subtitle: `−H ≥ ${oodThreshold.toFixed(4)}`,
          tone: isOodBranch ? "ood" : "confident",
          status: statusOf("ood"),
          selected: selectedNodeId === "ood",
          iconKey: "ood",
        },
      },
      {
        id: "kvk",
        type: "archNode",
        position: { x: 935, y: 230 },
        data: {
          code: "ESC",
          title: t.nodeKvk,
          subtitle: "Agronomist Packet",
          tone: "uncertain",
          status: statusOf("kvk"),
          selected: selectedNodeId === "kvk",
          iconKey: "kvk",
        },
      },
      {
        id: "ipm",
        type: "archNode",
        position: { x: 1125, y: 108 },
        data: {
          code: "OUT",
          title: t.stageAdvisory,
          subtitle: "EN / TE / HI · Active Only",
          tone: "confident",
          status: statusOf("ipm"),
          selected: selectedNodeId === "ipm",
          iconKey: "ipm",
        },
      },
    ];

    const builtEdges: ArchEdge[] = [
      {
        id: "e-tensor-quality",
        source: "tensor",
        target: "quality",
        type: "animatedBezier",
        data: { active: true, pulsing: isPulsing, strokeColor: "var(--primary)" },
      },
      {
        id: "e-quality-retake",
        source: "quality",
        sourceHandle: "bottom",
        target: "retake",
        targetHandle: "top",
        type: "animatedBezier",
        data: {
          active: effectiveScenario === "blurry",
          pulsing: effectiveScenario === "blurry" && isPulsing,
          strokeColor: "var(--status-uncertain)",
          branch: true,
        },
      },
      {
        id: "e-quality-plant",
        source: "quality",
        target: "plant",
        type: "animatedBezier",
        data: { active: reachedPlant, pulsing: reachedPlant && isPulsing, strokeColor: "var(--primary)" },
      },
      {
        id: "e-plant-nonplant",
        source: "plant",
        sourceHandle: "bottom",
        target: "nonplant",
        targetHandle: "top",
        type: "animatedBezier",
        data: {
          active: effectiveScenario === "non_plant",
          pulsing: effectiveScenario === "non_plant" && isPulsing,
          strokeColor: "var(--status-ood)",
          branch: true,
        },
      },
      {
        id: "e-plant-effnet",
        source: "plant",
        target: "effnet",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-effnet)" },
      },
      {
        id: "e-plant-dinov2",
        source: "plant",
        target: "dinov2",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-dinov2)" },
      },
      {
        id: "e-plant-bioclip",
        source: "plant",
        target: "bioclip",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-bioclip)" },
      },
      {
        id: "e-effnet-fusion",
        source: "effnet",
        target: "fusion",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-effnet)" },
      },
      {
        id: "e-dinov2-fusion",
        source: "dinov2",
        target: "fusion",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-dinov2)" },
      },
      {
        id: "e-bioclip-fusion",
        source: "bioclip",
        target: "fusion",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--trace-bioclip)" },
      },
      {
        id: "e-fusion-ood",
        source: "fusion",
        target: "ood",
        type: "animatedBezier",
        data: { active: reachedEnsemble, pulsing: reachedEnsemble && isPulsing, strokeColor: "var(--primary)" },
      },
      {
        id: "e-ood-kvk",
        source: "ood",
        sourceHandle: "bottom",
        target: "kvk",
        targetHandle: "top",
        type: "animatedBezier",
        data: {
          active: isOodBranch,
          pulsing: isOodBranch && isPulsing,
          strokeColor: "var(--status-uncertain)",
          branch: true,
        },
      },
      {
        id: "e-ood-ipm",
        source: "ood",
        target: "ipm",
        type: "animatedBezier",
        data: { active: isConfident, pulsing: isConfident && isPulsing, strokeColor: "var(--status-confident)" },
      },
    ];

    return { nodes: builtNodes, edges: builtEdges };
  }, [effectiveScenario, scanning, scenario, diagnosis, selectedNodeId, t, oodThreshold]);

  const activeSpec = NODE_SPECS[selectedNodeId] ?? NODE_SPECS["ood"]!;
  const activeTitle = activeSpec.titleKey ? t[activeSpec.titleKey] : activeSpec.fallbackTitle;

  const gaugeMin = -3.5;
  const gaugeMax = 0.0;
  const toGaugePct = (val: number) =>
    Math.min(100, Math.max(0, ((val - gaugeMin) / (gaugeMax - gaugeMin)) * 100));
  const thresholdPct = toGaugePct(oodThreshold);
  const scorePct = liveOodScore != null ? toGaugePct(liveOodScore) : null;
  const scorePasses = liveOodScore != null ? liveOodScore >= oodThreshold : null;

  const simButtons: { id: Exclude<SimulationScenario, "live">; label: string }[] = [
    { id: "confident", label: t.simConfident },
    { id: "blurry", label: t.simBlurry },
    { id: "non_plant", label: t.simNonPlant },
    { id: "ood", label: t.simOod },
  ];

  return (
    <section className="rounded-xl border border-border bg-card p-4 shadow-card sm:p-5" data-testid="pipeline-architecture">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-display text-2xl tracking-tight text-foreground">{t.pipelineTitle}</h2>
            <span className="rounded border border-border bg-surface-low px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-primary">
              {t.pipelineAvgBadge} · 102
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{t.pipelineSubtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
          <span className="inline-flex items-center gap-1.5 rounded border border-border-hairline bg-surface-low px-2 py-0.5 text-foreground">
            <span className="h-1.5 w-1.5 rounded-full bg-trace-effnet" aria-hidden="true" />
            {loadedModelNames[0] ?? "effnetv2_s"}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded border border-border-hairline bg-surface-low px-2 py-0.5 text-foreground">
            <span className="h-1.5 w-1.5 rounded-full bg-trace-dinov2" aria-hidden="true" />
            {loadedModelNames[1] ?? "dinov2_vitb14"}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded border border-border-hairline bg-surface-low px-2 py-0.5 text-foreground">
            <span className="h-1.5 w-1.5 rounded-full bg-trace-bioclip" aria-hidden="true" />
            {loadedModelNames[2] ?? "bioclip2_vitl14"}
          </span>
        </div>
      </div>

      {/* Interactive Simulation Path Strip */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface-low px-3 py-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
          {t.simTitle}
        </span>
        <div className="flex flex-wrap gap-1.5">
          {diagnosis && (
            <button
              type="button"
              onClick={() => {
                setScenario("live");
                fitGraph();
              }}
              aria-pressed={scenario === "live"}
              className={`rounded-md border px-2.5 py-1 font-mono text-[11px] font-semibold leading-normal ${
                scenario === "live"
                  ? "border-primary bg-primary text-primary-foreground"
                  : "border-border bg-card text-foreground hover:bg-accent"
              }`}
            >
              ● {t.simLive}
            </button>
          )}
          {simButtons.map((btn) => {
            const active = scenario === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => {
                  setScenario(btn.id);
                  fitGraph();
                }}
                aria-pressed={active}
                className={`rounded-md border px-2.5 py-1 text-[11px] font-medium leading-normal ${
                  active
                    ? "border-primary bg-primary text-primary-foreground"
                    : "border-border bg-card text-muted-foreground hover:bg-accent hover:text-foreground"
                }`}
              >
                {btn.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Vertical 5-step screening list on small screens (< 768px) */}
      <div className="mt-3 space-y-2 md:hidden" data-testid="pipeline-mobile-steps">
        <p className="font-mono text-[11px] font-semibold text-muted-foreground">
          {t.pipelineVerticalTitle}
        </p>
        <ol className="space-y-2">
          {[
            nodes.find((n) => n.id === "quality"),
            nodes.find((n) => n.id === "plant"),
            nodes.find((n) => n.id === "effnet"),
            nodes.find((n) => n.id === "ood"),
            nodes.find((n) => n.id === (effectiveScenario === "blurry" ? "retake" : effectiveScenario === "non_plant" ? "nonplant" : effectiveScenario === "ood" ? "kvk" : "ipm")),
          ]
            .filter((n): n is ArchNode => Boolean(n))
            .map((step, index) => {
              const stepStatus = step.data.status;
              const pillCls =
                stepStatus === "reject"
                  ? "border-status-ood/40 bg-status-ood-surface text-status-ood-ink"
                  : stepStatus === "pass"
                    ? "border-status-confident/40 bg-status-confident-surface text-status-confident-ink"
                    : "border-border-hairline bg-surface-low text-muted-foreground";
              return (
                <li key={`${step.id}-${index}`}>
                  <button
                    type="button"
                    onClick={() => setSelectedNodeId(step.id)}
                    className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2.5 text-left ${
                      selectedNodeId === step.id
                        ? "border-primary bg-accent/40"
                        : "border-border-hairline bg-surface-low"
                    }`}
                  >
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-foreground">
                        {index + 1}. {step.id === "effnet" ? t.stageEnsemble : step.data.title}
                      </p>
                      <p className="truncate font-mono text-xs text-muted-foreground">
                        {step.id === "effnet"
                          ? `EffNetV2-S · DINOv2 · BioCLIP 2${step.data.timingText ? ` · ${step.data.timingText}` : ""}`
                          : step.data.subtitle}
                      </p>
                    </div>
                    <span className={`shrink-0 rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${pillCls}`}>
                      {step.data.code}
                    </span>
                  </button>
                </li>
              );
            })}
        </ol>
      </div>

      {/* Full-Width React Flow Branching Canvas (>= 768px desktop/tablet) */}
      <div
        ref={flowWrapperRef}
        className="relative mt-3 hidden h-[300px] overflow-hidden rounded-lg border border-border-hairline bg-surface-low md:block lg:h-[325px]"
      >
        <Suspense
          fallback={
            <div
              aria-hidden="true"
              className="bg-optical-draft pointer-events-none absolute inset-0 opacity-50"
            />
          }
        >
          <LazyWebGLShaderBackdrop active={scanning || scenario !== "live"} />
        </Suspense>
        <div className="relative z-10 h-full w-full" style={{ width: "100%", height: "100%" }}>
          {containerReady && (
            <ReactFlow
              nodes={nodes}
              edges={edges}
              nodeTypes={NODE_TYPES}
              edgeTypes={EDGE_TYPES}
              fitView
              fitViewOptions={{ padding: 0.14 }}
              minZoom={0.2}
              maxZoom={1.25}
              zoomOnScroll={false}
              zoomOnPinch={false}
              zoomOnDoubleClick={false}
              panOnScroll={false}
              panOnDrag={false}
              preventScrolling={false}
              nodesDraggable={false}
              nodesConnectable={false}
              onInit={(instance) => {
                rfInstanceRef.current = instance;
                instance.fitView({ padding: 0.14 });
              }}
              onNodeClick={(_, node) => setSelectedNodeId(node.id)}
            />
          )}
        </div>
      </div>

      {/* Precision Node Telemetry Strip + Live Neg-Entropy Gauge */}
      <aside
        aria-label={t.nodeInspectorTitle}
        className="mt-3 grid gap-3 rounded-lg border border-border bg-surface-low p-3 text-xs md:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)_minmax(0,1fr)]"
      >
        <div className="rounded-md border border-border bg-card p-3">
          <div className="flex items-center justify-between gap-2 border-b border-border-hairline pb-1.5">
            <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              {t.nodeInspectorTitle}
            </span>
            <span className="rounded border border-border bg-surface-low px-1.5 py-0.5 font-mono text-[10px] font-semibold text-primary">
              {activeSpec.code}
            </span>
          </div>
          <h3 className="mt-2 font-display text-xl leading-tight text-foreground">{activeTitle}</h3>
          <p className="mt-1 font-mono text-[11px] text-primary">{activeSpec.quantization}</p>
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          <div className="rounded-md border border-border bg-card p-3">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t.stageInspectorRule}
            </p>
            <p className="mt-1 leading-relaxed text-foreground">{activeSpec.rule}</p>
          </div>
          <div className="rounded-md border border-border bg-card p-3">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t.stageInspectorFallback}
            </p>
            <p className="mt-1 leading-relaxed text-foreground">{activeSpec.fallback}</p>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-md border border-border bg-card p-3">
          <div className="flex flex-wrap items-center justify-between gap-1.5 font-mono text-[10px]">
            <span className="font-semibold uppercase tracking-wider text-muted-foreground">
              {t.oodGaugeTitle}
            </span>
            <span
              className={`tabular-readout rounded px-1.5 py-0.5 font-semibold ${
                scorePasses === null
                  ? "bg-surface-low text-foreground"
                  : scorePasses
                    ? "bg-status-confident-surface text-status-confident-ink"
                    : "bg-status-ood-surface text-status-ood-ink"
              }`}
            >
              {liveOodScore != null
                ? `${liveOodScore.toFixed(4)} · ${scorePasses ? t.oodPassLabel : t.oodRejectLabel}`
                : `τ ${oodThreshold.toFixed(4)}`}
            </span>
          </div>
          <div className="relative my-3 h-2.5 w-full overflow-hidden rounded-full bg-surface-high">
            <div
              aria-hidden="true"
              className="absolute inset-y-0 left-0 bg-status-ood-surface"
              style={{ width: `${thresholdPct}%` }}
            />
            <div
              aria-hidden="true"
              className="absolute inset-y-0 right-0 bg-status-confident-surface"
              style={{ left: `${thresholdPct}%` }}
            />
            <div
              aria-hidden="true"
              title={`Threshold ${oodThreshold.toFixed(4)}`}
              className="absolute inset-y-0 w-0.5 bg-foreground"
              style={{ left: `${thresholdPct}%` }}
            />
            {scorePct != null && (
              <div
                aria-hidden="true"
                className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-card ${
                  scorePasses ? "bg-status-confident" : "bg-status-ood"
                }`}
                style={{ left: `${scorePct}%` }}
              />
            )}
          </div>
          <div className="tabular-readout flex items-center justify-between font-mono text-[10px] text-muted-foreground">
            <span>-3.50</span>
            <span>τ {oodThreshold.toFixed(2)}</span>
            <span>0.00</span>
          </div>
        </div>
      </aside>
    </section>
  );
}
