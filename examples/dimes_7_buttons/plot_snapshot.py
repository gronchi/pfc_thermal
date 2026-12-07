"""Plot the saved finite-volume field and mesh from the seven-button example."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pyvista as pv


def plot_snapshot(path, screenshot, interactive=False, html=None):
    with np.load(path) as data:
        i, j, _ = data["coords"].T
        x, y = data["x_faces"], data["y_faces"]
        lower = np.column_stack((x[i], y[j], data["lower_z"]))
        upper = np.column_stack((x[i + 1], y[j + 1], data["upper_z"]))
        # VTK voxel order: x varies fastest, followed by y and then height.
        corners = np.array([[dx, dy, dz] for dz in (0, 1)
                            for dy in (0, 1) for dx in (0, 1)], dtype=bool)
        vertices = np.where(corners, upper[:, None, :], lower[:, None, :])
        cells = np.arange(vertices.shape[0] * 8).reshape(-1, 8)
        grid = pv.UnstructuredGrid({pv.CellType.VOXEL: cells}, vertices.reshape(-1, 3) * 1000)
        grid.cell_data["temperature_K"] = data["temperature_K"]
        grid.cell_data["tungsten"] = data["is_tungsten"].astype(int)
        time_s = float(data["time_s"])

    plot = pv.Plotter(shape=(1, 3), window_size=(1980, 660), off_screen=not interactive)
    limits = grid.get_data_range("temperature_K")
    for col, title in enumerate((f"Head at {time_s:g} s", "Radial section: y = 0.5 mm",
                                 "S6 mesh: x = -10.5 mm")):
        plot.subplot(0, col)
        plot.set_background("white")
        plot.add_text(title, font_size=15, color="black")
        if col < 2:
            field = (grid.clean().extract_surface(algorithm="dataset_surface") if col == 0
                     else grid.slice(normal="y", origin=(0, 0.5, 0)))
            plot.add_mesh(field, scalars="temperature_K", clim=limits, cmap="inferno",
                          lighting=False, show_edges=col == 1, edge_color="gray",
                          show_scalar_bar=col == 0,
                          scalar_bar_args=dict(title="Temperature (K)", color="black",
                                               fmt="%.0f", n_labels=5))
            if col == 0:
                plot.view_isometric()
            else:
                plot.view_xz()
        else:
            section = grid.slice(normal="x", origin=(-10.5, 0, 0))
            # Window of complete mesh cells around the S6 neck, lip and rear.
            centers = section.cell_centers().points
            detail = section.extract_cells((np.abs(centers[:, 1]) < 8) & (centers[:, 2] > -8))
            plot.add_mesh(detail, scalars="tungsten", cmap=["#bac6cd", "#dd9755"],
                          clim=(0, 1), lighting=False, show_edges=True, edge_color="#253644",
                          show_scalar_bar=False)
            plot.add_legend([("Tungsten", "#dd9755"), ("Graphite", "#bac6cd")],
                            loc="lower right", bcolor="white", face="rectangle")
            plot.view_yz()
        plot.enable_parallel_projection()
        plot.reset_camera()
    if html:
        from pfc_thermal.dimes_head.pyvista import export_plotter_html
        export_plotter_html(plot, html)
    plot.show(screenshot=str(screenshot))


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "output"
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=output / "temperature_4800ms.npz")
    parser.add_argument("--png", type=Path, default=output / "temperature_mesh_sections.png")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    plot_snapshot(args.snapshot, args.png, args.interactive, args.html)
