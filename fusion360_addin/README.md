# KST Analysis Wizard -- Fusion 360 Add-in

Python add-in for Fusion 360 that provides the **KST Analysis Tool** and **KST Optimization Tool** (constraint definition, prepare input, run analysis/optimization).

## Supported constraint types

The wizard supports all four KST constraint types:

| Type | Location pick | Orientation pick | Notes |
|------|--------------|-----------------|-------|
| **Point** | Vertex, sketch point, edge/sketch-line midpoint, face point, or construction-plane origin | Face/plane normal, edge/sketch-line direction, or Two Points (vector) | Orientation method selectable via dropdown |
| **Pin** | Vertex, sketch point, edge/sketch-line midpoint, face point, or construction-plane origin | Edge, sketch line, or cylindrical face (axis direction) | Supports stitched NURBS cylinders from IGES imports |
| **Line** | Edge/sketch line (Select Edge mode) *or* two picked points/edge midpoints/sketch-line midpoints | Optional normal reference | Line method selectable via dropdown |
| **Plane** | Face or construction plane | (none needed) | Circular detection works on NURBS faces from IGES imports |

### Orientation methods

The **Orientation method** dropdown adapts to the selected constraint type:

**Point:**
- **Normal to Plane** (default) -- pick a face; its normal defines orientation
- **Two Points** -- pick two vertices; the vector between them defines orientation
- **Along Line/Axis** -- pick an edge; its direction defines orientation

**Line:**
- **Select Edge** (default) -- pick a straight edge; midpoint, direction, and length are extracted
- **Two Points** -- pick two vertices or edge midpoints to define a straight line between them (useful when the model has curved edges or filleted corners)

### Selection inputs

Each constraint type shows dedicated selection inputs with appropriate filters:

- **Point/Pin**: "Location" (vertices, edges, faces) + "Orientation" (faces, edges)
- **Line / Select Edge**: "Contact edge" (edges only)
- **Line / Two Points**: "Point 1" + "Point 2" (vertices, edges)
- **Plane**: "Contact face" (faces only)

A dynamic help text box updates per type+method to guide the user.

### In-dialog workflow helpers

The analysis command includes workflow helpers in the Fusion dialog:

- **Save Config** / **Load Config** — Persist or restore the constraint table as `constraint_config.json` under `~/Documents/KstAnalysis/` (or your chosen output folder).
- **Invert Direction** — Flip orientation when adding or updating rows (for **Line**, also flips the constraint normal direction).
- **Update Selected** + **Edit Index** — Re-select geometry for an existing row (1-based index in the table).

## Run in Fusion 360 (from repo)

1. **Open Fusion 360** and have a design open (or any document).
2. Go to **UTILITIES** tab > **Scripts and Add-Ins** (or **ADD-INS** > **Scripts and Add-Ins**).
3. In the **Add-Ins** tab, click the **green "+"** (Add script or add-in).
4. Browse to this repo and select the **`KstAnalysis`** folder:
   - Full path example: `C:\Users\<You>\kst-rating-tool\fusion360_addin\KstAnalysis`
   - The folder must contain `KstAnalysis.manifest` and `KstAnalysis.py`.
5. Click **Run** (or enable **Run on startup** if you want it to load every time).
6. In the **SOLID** or **DESIGN** workspace, find **KST Analysis Wizard** and **KST Optimization Wizard** in the **Scripts and Add-Ins** panel (or **Add-Ins** panel) and click to open the wizards.

The add-in expects the rest of the repo (especially `src/kst_rating_tool`) to be present so that **Run Analysis** can run the Python backend. The repo root is inferred from the add-in path; keep the project structure intact.

## If Run Analysis says "kst_rating_tool not found"

- Make sure you added the **`KstAnalysis`** folder that lives **inside** the repo (`kst-rating-tool\fusion360_addin\KstAnalysis`), not a copy elsewhere. The code looks for `repo/src` relative to the add-in path.
- If you copied the add-in to Fusion's ApplicationPlugins folder, you must either run from the repo as above or use the bundle script (see below) so `kst_rating_tool` is included.

## Install as a bundle (optional)

To install so Fusion loads it from its own add-in folder (no need to point at the repo each time):

1. Run the bundle script from the repo root:
   ```bash
   python fusion360_addin/build_bundle.py
   ```
   This creates `fusion360_addin/KstAnalysis.bundle` with the add-in and a copy of `kst_rating_tool`.

   To validate that bundled Python code is in sync with `src/kst_rating_tool`:

   ```bash
   python fusion360_addin/build_bundle.py --verify
   ```

2. Copy the folder **`KstAnalysis.bundle`** into Fusion 360's add-in location:
   - **Windows:** `%APPDATA%\Autodesk\ApplicationPlugins\`
   - So the result is: `%APPDATA%\Autodesk\ApplicationPlugins\KstAnalysis.bundle\`

3. Restart Fusion 360. The add-in should appear under **Scripts and Add-Ins** > **Add-Ins**; run it from there.

## Wizard input JSON (v2)

When you click **Run Analysis** (or the command's OK button), the add-in writes a `wizard_input.json` file to `~/Documents/KstAnalysis/` with the following structure:

```json
{
  "version": 2,
  "point_contacts": [[x, y, z, nx, ny, nz]],
  "pins":           [[cx, cy, cz, ax, ay, az]],
  "lines":          [[mx, my, mz, lx, ly, lz, nx, ny, nz, length]],
  "planes":         [
    [px, py, pz, nx, ny, nz, 1, ux, uy, uz, width, vx, vy, vz, height],
    [px, py, pz, nx, ny, nz, 2, radius]
  ]
}
```

The external script `scripts/run_wizard_analysis.py` reads this JSON, builds a `ConstraintSet` with all four constraint types, and runs the analysis.

**Unit handling:** The add-in detects the Fusion document's display unit (`mm`, `in`, or `cm`) and always writes positions/lengths to the JSON in **millimeters** (converted from Fusion's internal centimeters). When the document unit is **inches**, the add-in automatically passes `--units inches` to the analysis script so results are computed in inches for direct comparison against inch-scale reference data (e.g. dissertation baselines). Direction vectors are dimensionless and left unchanged.

For optimization, `scripts/run_wizard_optimization.py` accepts wizard optimization JSON with candidate matrices for Point/Pin/Line/Plane constraints.

## Requirements

- Fusion 360 (Windows or Mac).
- The **kst_rating_tool** package (in `../src` when running from repo, or bundled inside the add-in).
- A system Python with `numpy` installed (for external analysis and optimization scripts).

## Runtime model

- UI host: Fusion command wizard in `KstAnalysis`.
- Serialization contract: v2 JSON in `docs/dev/GENERIC_INPUT_FORMAT.md`.
- Compute backend:
  - `scripts/run_wizard_analysis.py`
  - `scripts/run_wizard_optimization.py`
- In bundle mode, the `kst_rating_tool` copy is loaded from `KstAnalysis.bundle/kst_rating_tool`.

## IGES import compatibility

When importing IGES files into Fusion 360, some geometry may degrade:

- **Cylindrical faces** (e.g. screw holes split into two half-cylinder surfaces) may become `NurbsSurface3D` after stitching instead of native `Cylinder3D`. The add-in detects this by inspecting boundary edges for circular/arc geometry to derive the axis.
- **Planar face normals** on NURBS surfaces are evaluated via the Fusion surface evaluator API (`getNormalAtPoint`) when the geometry object doesn't expose a `.normal` property directly.
- **Circular plane detection** checks boundary edges for circles/arcs, not just the surface type name, so NURBS faces from IGES that are geometrically cylindrical are correctly classified.
- **Point extraction** from entities with no valid geometry shows an error message instead of silently placing the constraint at the origin.

## Troubleshooting

- **Buttons don't appear:** Confirm the add-in is **Run** (green check) in Scripts and Add-Ins. Try closing and reopening the panel or restarting Fusion.
- **Wizard window doesn't open:** Fusion's Python may block UI. Ensure no modal dialogs are waiting; try running the command again.
- **"No module named 'tkinter'":** Fusion's embedded Python should include tkinter; if not, report the Fusion/Python version.
- **Analysis fails with "Missing external script":** The add-in infers the repo root from the add-in path. Ensure the repo structure is intact and `scripts/run_wizard_analysis.py` exists.
