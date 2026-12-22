# Task: Build "Sketch2CAD" beta

Build a small, working web app that converts a clean digital line sketch
(PNG/JPG) into a CAD drawing at real-world size, downloadable as DXF and DWG.
Prioritise a working end-to-end flow over extra features.

## User flow
1. Upload a PNG or JPG sketch (dark lines on a light background, max 15 MB).
2. Enter width (X) and height (Y) in feet and inches.
   Accept: 5'6", 5' 6 1/2", 66", 5.5'. A bare number means inches.
3. Choose a sizing mode:
   - Stretch: match width and height exactly
   - Keep proportions: match width only, or height only
   Warn if the entered ratio differs from the sketch ratio by more than 2%.
4. Click Convert and see the result overlaid on the original sketch.
5. Adjust smoothness (tolerance) and convert again.
6. Click an entity to select it and delete it.
7. Download DXF or DWG.

## Stack
- web/: React, TypeScript, Vite, Tailwind. SVG for the preview.
- api/: Python 3.11+, FastAPI. Imports the engine, contains no geometry logic.
- engine/: pure Python. OpenCV, scikit-image, sknw, NumPy, SciPy, Shapely, ezdxf.
- dwg-export/: small .NET command-line tool using ACadSharp.
  Reads geometry JSON and writes DWG. The API calls it as a subprocess.
- Storage: local folder with one directory per job. No database.
- One Dockerfile that runs everything.

## Engine pipeline (keep this order)
1. Preprocess: grayscale, denoise, threshold, remove small specks.
2. Skeletonize strokes to 1px centerlines. Do not trace both stroke edges.
3. Build a graph of paths and junctions. Prune short spurs. Keep closed loops.
4. Split paths at junctions and sharp corners.
5. Convert points to inches BEFORE fitting. Take the scale from the bounding
   box of the centerlines, not the image size. Flip Y so that up is positive.
   Put the lower-left corner at (0,0).
6. Fit each segment with the simplest shape within tolerance, in this order:
   line, arc or circle, 2-3 tangent arcs, spline.
   Never output a curve as many tiny line segments.
7. Clean up: join endpoints, remove duplicates, recompute corners by
   intersecting neighbouring shapes. Ignore pixels right next to junctions
   when fitting, because skeletonizing distorts them.
8. Regularize (user can turn this off): snap lines within 1 degree of
   horizontal or vertical, and merge radii that are within tolerance.
9. Validate: report final width and height, maximum deviation from the
   centerlines, number of open ends, and entity counts by type.

Tolerance: default to the larger of 1/16 inch or 1.5 pixels converted to
inches. Expose it as a setting.

## Geometry JSON
This is the single source of truth for the preview and both exporters.
- Top level: units ("in"), width, height, entities, report
- Every entity: id, type, layer
- line: start, end
- arc: center, radius, startAngle, endAngle (degrees, counter-clockwise)
- circle: center, radius
- spline: degree, controlPoints, knots

## Export
- Use real LINE, ARC, CIRCLE and SPLINE entities at 1:1 scale.
- Set units to inches ($INSUNITS=1) and architectural display ($LUNITS=4).
- DXF: use ezdxf, R2010 format, and run the ezdxf audit.
- DWG: use the AutoCAD 2004 format (AC1018).
- If DWG export fails, show a clear error and keep DXF download working.
  Never rename a DXF file to .dwg.

## API
- POST /api/jobs: upload an image, returns the job id and detected sketch ratio
- POST /api/jobs/{id}/convert: size, mode, tolerance, regularize;
  returns geometry JSON
- PUT /api/jobs/{id}/geometry: save after entities are deleted
- GET /api/jobs/{id}/download?format=dxf|dwg
Validate file type and size. Use generated file names, never user file names.
Return readable errors for blank images, photos and invalid dimensions.

## Tests
Generate synthetic sketches with known geometry: a rectangle, a circle,
an arch (two vertical lines plus a semicircle), a simple floor plan, and
a free-form curve. The beta is done when:
- The rectangle gives 4 lines, and the circle gives 1 circle.
- The arch gives lines plus an arc, with no spline.
- The free-form curve gives splines or arcs, not many short lines.
- Final width and height match the input within tolerance.
- An image with large blank margins still gives the correct size.
- The DXF passes the ezdxf audit.
- The DWG reads back through ACadSharp with the same entity counts and extents.
- Feet-and-inches parsing is tested for every format listed above.

## Build order
Finish and test each step before starting the next.
1. DWG spike: export one line, arc, circle and spline to DWG and read it back.
   If this does not work, stop and tell me what failed.
2. Engine as a command-line tool:
   python -m engine sketch.png --width "3'6\"" --height "2'" --out result.dxf
3. API
4. Web app
5. Docker and README

## Not in this beta
Login, payments, database, AI models, phone photo correction, text recognition,
hatching, point-by-point editing. Do not add these.

## Rules
- Do not fake results or hard-code output to pass tests.
- Do not weaken a test to make it pass. Tell me if a target is not reachable.
- Check current library docs before using ACadSharp or ezdxf APIs.
- Pin dependency versions, and prefer simple code over abstractions.
- At the end, list what works, what does not, and how to run it.
- I will test the DWG in AutoCAD myself. Do not claim that it was tested there.