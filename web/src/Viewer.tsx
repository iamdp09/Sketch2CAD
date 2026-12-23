// SVG preview: the sketch image in its own pixel coordinates, with the drawing on
// top (paths computed in the same coordinates). Zoom with the wheel or the buttons,
// drag to pan. Strokes use non-scaling-stroke so their width stays constant.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apply, entityPath, type Matrix } from "./geometry";
import type { Entity, XY } from "./types";

export const COLORS: Record<Entity["type"], string> = {
  line: "#2563eb",
  arc: "#16a34a",
  circle: "#c026d3",
  spline: "#ea580c",
};

interface Props {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  entities: Entity[];
  matrix: Matrix;
  deleted: Set<string>;
  selected: string | null;
  onSelect: (id: string | null) => void;
  showSketch: boolean;
  showDrawing: boolean;
  sketchOpacity: number;
  openEnds: XY[] | null; // in the coordinates of openEndsMatrix
  openEndsMatrix: Matrix;
}

interface View {
  x: number;
  y: number;
  w: number;
  h: number;
}

export default function Viewer(p: Props) {
  const svgRef = useRef<SVGSVGElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const fit = useCallback(
    (): View => ({ x: 0, y: 0, w: p.imageWidth, h: p.imageHeight }),
    [p.imageWidth, p.imageHeight],
  );
  const [view, setView] = useState<View>(fit);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const drag = useRef<{ x: number; y: number; view: View; moved: boolean } | null>(null);

  useEffect(() => setView(fit()), [fit]);

  useEffect(() => {
    const el = boxRef.current!;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // screen pixels per image pixel (preserveAspectRatio "meet")
  const scale = Math.min(size.w / view.w, size.h / view.h);

  const toSvg = (clientX: number, clientY: number) => {
    const svg = svgRef.current!;
    const pt = new DOMPoint(clientX, clientY).matrixTransform(svg.getScreenCTM()!.inverse());
    return { x: pt.x, y: pt.y };
  };

  const zoomAt = (cx: number, cy: number, k: number) =>
    setView((v) => {
      const w = Math.min(Math.max(v.w / k, 2), p.imageWidth * 20);
      const kk = v.w / w;
      return { x: cx - (cx - v.x) / kk, y: cy - (cy - v.y) / kk, w, h: v.h / kk };
    });

  useEffect(() => {
    const svg = svgRef.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const q = toSvg(e.clientX, e.clientY);
      zoomAt(q.x, q.y, Math.exp(-e.deltaY * 0.0015));
    };
    svg.addEventListener("wheel", onWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onWheel);
  });

  const zoomCenter = (k: number) => zoomAt(view.x + view.w / 2, view.y + view.h / 2, k);

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    drag.current = { x: e.clientX, y: e.clientY, view, moved: false };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 4) return;
    if (!d.moved) svgRef.current!.setPointerCapture(e.pointerId);
    d.moved = true;
    setView({ ...d.view, x: d.view.x - dx / scale, y: d.view.y - dy / scale });
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (d && !d.moved) {
      const id = (e.target as Element).getAttribute("data-id");
      p.onSelect(id);
    }
  };

  const paths = useMemo(
    () => p.entities.map((e) => ({ e, d: entityPath(p.matrix, e) })),
    [p.entities, p.matrix],
  );

  const visible = paths.filter(({ e }) => !p.deleted.has(e.id));
  const sel = visible.find(({ e }) => e.id === p.selected);

  return (
    <div ref={boxRef} className="relative h-full w-full overflow-hidden rounded-lg border border-slate-300 bg-white">
      <svg
        ref={svgRef}
        data-testid="viewer"
        className="h-full w-full touch-none select-none"
        style={{ cursor: drag.current?.moved ? "grabbing" : "default" }}
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        preserveAspectRatio="xMidYMid meet"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      >
        {p.showSketch && (
          <image
            href={p.imageUrl}
            x={0}
            y={0}
            width={p.imageWidth}
            height={p.imageHeight}
            preserveAspectRatio="none"
            opacity={p.sketchOpacity}
            style={{ imageRendering: scale > 3 ? "pixelated" : "auto" }}
          />
        )}
        {!p.showSketch && (
          <rect x={0} y={0} width={p.imageWidth} height={p.imageHeight} fill="none" stroke="#e2e8f0" vectorEffect="non-scaling-stroke" />
        )}
        {p.showDrawing && (
          <g fill="none" strokeLinecap="round" strokeLinejoin="round" data-testid="drawing">
            {visible.map(({ e, d }) => (
              <path key={e.id} d={d} stroke={COLORS[e.type]} strokeWidth={1.5} vectorEffect="non-scaling-stroke"
                data-entity={e.id} data-type={e.type} />
            ))}
            {sel && (
              <path d={sel.d} stroke="#dc2626" strokeWidth={4} vectorEffect="non-scaling-stroke" />
            )}
            {/* wide invisible strokes on top make thin shapes easy to click */}
            {visible.map(({ e, d }) => (
              <path key={`hit-${e.id}`} d={d} stroke="transparent" strokeWidth={12} vectorEffect="non-scaling-stroke"
                pointerEvents="stroke" style={{ cursor: "pointer" }} data-id={e.id} />
            ))}
          </g>
        )}
        {p.openEnds &&
          p.openEnds.map((q, i) => {
            const [x, y] = apply(p.openEndsMatrix, q);
            return (
              <circle key={i} cx={x} cy={y} r={9 / scale} fill="none" stroke="#dc2626" strokeWidth={2}
                vectorEffect="non-scaling-stroke" pointerEvents="none" data-testid="open-end" />
            );
          })}
      </svg>
      <div className="absolute right-2 top-2 flex gap-1">
        <button type="button" className="btn-tool" onClick={() => zoomCenter(1.5)} title="Zoom in">+</button>
        <button type="button" className="btn-tool" onClick={() => zoomCenter(1 / 1.5)} title="Zoom out">−</button>
        <button type="button" className="btn-tool px-2" onClick={() => setView(fit())} title="Fit to screen">Fit</button>
      </div>
      <div className="pointer-events-none absolute bottom-2 left-2 rounded bg-white/80 px-2 py-0.5 text-xs text-slate-500">
        {Math.round(scale * 100)}% · scroll to zoom, drag to pan, click a shape to select
      </div>
    </div>
  );
}
