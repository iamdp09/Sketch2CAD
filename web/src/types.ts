// Geometry JSON from the API (see SPEC.md "Geometry JSON"). Coordinates in inches,
// Y up, lower-left corner at (0,0).
export type XY = [number, number];

export type Entity =
  | { id: string; type: "line"; layer: string; start: XY; end: XY }
  | { id: string; type: "arc"; layer: string; center: XY; radius: number; startAngle: number; endAngle: number }
  | { id: string; type: "circle"; layer: string; center: XY; radius: number }
  | { id: string; type: "spline"; layer: string; degree: number; controlPoints: XY[]; knots: number[] };

export interface PixelTransform {
  x0: number;
  y1: number;
  sx: number;
  sy: number;
  dx: number;
  dy: number;
  /** SVG matrix(a b c d e f): inches -> image coordinates (top-left origin, Y down). */
  svgMatrix: [number, number, number, number, number, number];
}

export interface Report {
  width: number;
  height: number;
  tolerance: number;
  maxDeviation: number;
  deviationRatio: number;
  maxDeviationCenterlineToGeometry: number;
  maxDeviationGeometryToCenterline: number;
  maxDeviationIncludingJunctions: number;
  openEnds: number;
  openEndPoints: XY[];
  counts: Record<string, number>;
  warnings: string[];
  mode: "stretch" | "width" | "height";
  regularize: boolean;
  sketchRatio: number | null;
  strokeWidthPx: number;
  upscale: number;
  pixelTransform: PixelTransform;
  sizeText: string;
  imageWidth: number;
  imageHeight: number;
  deletedIds?: string[];
}

export interface Geometry {
  jobId: string;
  units: "in";
  width: number;
  height: number;
  entities: Entity[];
  report: Report;
}

export interface Job {
  jobId: string;
  format: string;
  bytes: number;
  widthPx: number;
  heightPx: number;
  sketchRatio: number | null;
  strokeWidthPx: number;
  imageWidth: number;
  imageHeight: number;
}

export type Mode = "stretch" | "width" | "height";
