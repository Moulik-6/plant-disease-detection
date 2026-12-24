const MAX_DIMENSION = 1280;
const SIZE_THRESHOLD_BYTES = 500 * 1024;
const JPEG_QUALITY = 0.85;

/**
 * Downscales large leaf captures (> 1280px max edge or > 500 KB) on an offscreen canvas
 * so rural cellular uploads stay fast while keeping foliar lesions sharp for Gate 1 & Gate 2.
 * Falls back gracefully to the original file if canvas/image decode fails or in SSR/jsdom.
 */
export async function compressLeafImage(file: File): Promise<File> {
  if (
    typeof window === "undefined" ||
    typeof document === "undefined" ||
    typeof URL === "undefined" ||
    typeof Image === "undefined" ||
    /jsdom/i.test(navigator.userAgent ?? "")
  ) {
    return file;
  }

  if (!file.type.startsWith("image/") || file.type === "image/svg+xml") {
    return file;
  }

  const objectUrl = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Image decode failed"));
      el.src = objectUrl;
    });

    const width = img.naturalWidth || img.width;
    const height = img.naturalHeight || img.height;
    if (width <= 0 || height <= 0) return file;

    const maxEdge = Math.max(width, height);
    const needsResize = maxEdge > MAX_DIMENSION || file.size > SIZE_THRESHOLD_BYTES;
    if (!needsResize) return file;

    const scale = maxEdge > MAX_DIMENSION ? MAX_DIMENSION / maxEdge : 1;
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    if (!ctx) return file;

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, targetW, targetH);

    const blob = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY);
    });
    if (!blob) return file;

    if (scale === 1 && blob.size >= file.size) {
      return file;
    }

    const stem = file.name.replace(/\.[^.]+$/, "") || "leaf-scan";
    return new File([blob], `${stem}.jpg`, {
      type: "image/jpeg",
      lastModified: file.lastModified || Date.now(),
    });
  } catch {
    return file;
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
