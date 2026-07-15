import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.targets import Gaussian_20mode, Gaussian_10D_for_optimize, Gaussian_2D, T_Student_2D


MODE_RESULTS_DIR = Path("Results") / "mode_results"
MODE_PLOTS_DIR = Path("Results") / "mode_plots"
MODE_PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_mode_result(*names):
    for name in names:
        path = MODE_RESULTS_DIR / name
        if path.exists():
            return np.load(path)
    searched = ", ".join(str(MODE_RESULTS_DIR / name) for name in names)
    raise FileNotFoundError(f"Could not find any mode-result file among: {searched}")

plt.rcParams['font.size'] = 16
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['legend.fontsize'] = 16
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['figure.titlesize'] = 22


fig = plt.figure(figsize=(24, 18))

ax1 = fig.add_subplot(2, 2, 1, projection="3d")

ax1.tick_params(axis='z', labelsize=14)

x_20mode = np.linspace(0, 10, 200)
y_20mode = np.linspace(0, 10, 200)
points_20mode = load_mode_result(
    "negated_gaussian_20mode_cluster.npy",
    "negated_gaussian_20mode_for_optimize_cluster.npy",
)
solved_values_20mode = load_mode_result(
    "negated_gaussian_20mode_value.npy",
    "negated_gaussian_20mode_for_optimize_value.npy",
)

X_20mode, Y_20mode = np.meshgrid(x_20mode, y_20mode)
XY_20mode = np.column_stack([X_20mode.ravel(), Y_20mode.ravel()])
Z_20mode = Gaussian_20mode(XY_20mode).reshape(X_20mode.shape)
solved_values_20mode_neg = -solved_values_20mode
actual_values_20mode = Gaussian_20mode(points_20mode)

surf1 = ax1.plot_surface(X_20mode, Y_20mode, Z_20mode, cmap="viridis", alpha=0.9, linewidth=0, antialiased=True, rstride=2, cstride=2)
scatter_solved1 = ax1.scatter(points_20mode[:, 0], points_20mode[:, 1], solved_values_20mode_neg, c="red", s=60, marker="o", depthshade=True, label="Optimized points")
scatter_actual1 = ax1.scatter(points_20mode[:, 0], points_20mode[:, 1], actual_values_20mode, c="blue", s=60, marker="^", depthshade=True, label="Actual values")

ax1.set_xlabel(r"$\theta_1$", fontsize=18, labelpad=15)
ax1.set_ylabel(r"$\theta_2$", fontsize=18, labelpad=15)
ax1.set_zlabel(r"$f(\theta)$", fontsize=18, labelpad=15)
ax1.set_title('(a) Gaussian 20-mode', fontsize=20, pad=25, weight='bold')
ax1.view_init(elev=30, azim=45)


ax2 = fig.add_subplot(2, 2, 2, projection="3d")
ax2.tick_params(axis='z', labelsize=14)

x_gau2d = np.linspace(-15, 15, 200)
y_gau2d = np.linspace(-15, 15, 200)
points_gau2d = load_mode_result("negated_gaussian_2d_cluster.npy")
solved_values_gau2d = load_mode_result("negated_gaussian_2d_value.npy")

X_gau2d, Y_gau2d = np.meshgrid(x_gau2d, y_gau2d)
XY_gau2d = np.column_stack([X_gau2d.ravel(), Y_gau2d.ravel()])
Z_gau2d = Gaussian_2D(XY_gau2d).reshape(X_gau2d.shape)
solved_values_gau2d_neg = -solved_values_gau2d
actual_values_gau2d = Gaussian_2D(points_gau2d)

surf2 = ax2.plot_surface(X_gau2d, Y_gau2d, Z_gau2d, cmap="viridis", alpha=0.9, linewidth=0, antialiased=True, rstride=2, cstride=2)
scatter_solved2 = ax2.scatter(points_gau2d[:, 0], points_gau2d[:, 1], solved_values_gau2d_neg, c="red", s=60, marker="o", depthshade=True, label="Optimized points")
scatter_actual2 = ax2.scatter(points_gau2d[:, 0], points_gau2d[:, 1], actual_values_gau2d, c="blue", s=60, marker="^", depthshade=True, label="Actual values")

ax2.set_xlabel(r"$\theta_1$", fontsize=18, labelpad=15)
ax2.set_ylabel(r"$\theta_2$", fontsize=18, labelpad=15)
ax2.set_zlabel(r"$f(\theta)$", fontsize=18, labelpad=15)
ax2.set_title('(b) Gaussian 2D', fontsize=20, pad=25, weight='bold')
ax2.view_init(elev=30, azim=45)

ax3 = fig.add_subplot(2, 2, 3, projection="3d")
ax3.tick_params(axis='z', labelsize=14)

x_student2d = np.linspace(-15, 15, 200)
y_student2d = np.linspace(-15, 15, 200)
points_student2d = load_mode_result("negated_t_student_2d_cluster.npy")
solved_values_student2d = load_mode_result("negated_t_student_2d_value.npy")

X_student2d, Y_student2d = np.meshgrid(x_student2d, y_student2d)
XY_student2d = np.column_stack([X_student2d.ravel(), Y_student2d.ravel()])
Z_student2d = T_Student_2D(XY_student2d).reshape(X_student2d.shape)
solved_values_student2d_neg = -solved_values_student2d
actual_values_student2d = T_Student_2D(points_student2d)

surf3 = ax3.plot_surface(X_student2d, Y_student2d, Z_student2d, cmap="viridis", alpha=0.9, linewidth=0, antialiased=True, rstride=2, cstride=2)
scatter_solved3 = ax3.scatter(points_student2d[:, 0], points_student2d[:, 1], solved_values_student2d_neg, c="red", s=60, marker="o", depthshade=True, label="Optimized points")
scatter_actual3 = ax3.scatter(points_student2d[:, 0], points_student2d[:, 1], actual_values_student2d, c="blue", s=60, marker="^", depthshade=True, label="Actual values")

ax3.set_xlabel(r"$\theta_1$", fontsize=18, labelpad=15)
ax3.set_ylabel(r"$\theta_2$", fontsize=18, labelpad=15)
ax3.set_zlabel(r"$f(\theta)$", fontsize=18, labelpad=15)
ax3.set_title('(c) T-Student 2D', fontsize=20, pad=25, weight='bold')
ax3.view_init(elev=30, azim=45)

ax4 = fig.add_subplot(2, 2, 4, projection="3d")
ax4.tick_params(axis='z', labelsize=14)

x_10d = np.linspace(-4, 10, 200)
y_10d = np.linspace(0, 6, 200)
X_10d, Y_10d = np.meshgrid(x_10d, y_10d)
XY_10d = np.column_stack([X_10d.ravel(), Y_10d.ravel()])

Z_flat_10d = np.zeros(XY_10d.shape[0])
for i, (x_val, y_val) in enumerate(XY_10d):
    point_10d = np.array([x_val, y_val] + [0] * 8)
    Z_flat_10d[i] = Gaussian_10D_for_optimize(point_10d, threshold=False)
Z_10d = Z_flat_10d.reshape(X_10d.shape)

points_10d = load_mode_result("negated_gaussian_10D_cluster.npy", "negated_gaussian_10d_cluster.npy")
solved_values_10d = load_mode_result("negated_gaussian_10D_value.npy", "negated_gaussian_10d_value.npy")
solved_values_10d_neg = -solved_values_10d
actual_values_10d = np.array([Gaussian_10D_for_optimize(point, threshold=False) for point in points_10d])

surf4 = ax4.plot_surface(X_10d, Y_10d, Z_10d, cmap="viridis", alpha=0.9, linewidth=0, antialiased=True, rstride=2, cstride=2)
scatter_solved4 = ax4.scatter(points_10d[:, 0], points_10d[:, 1], solved_values_10d_neg, c="red", s=60, marker="o", depthshade=True, label="Optimized points", edgecolors='black', linewidth=0.5)
scatter_actual4 = ax4.scatter(points_10d[:, 0], points_10d[:, 1], actual_values_10d, c="blue", s=60, marker="^", depthshade=True, label="Actual values", edgecolors='black', linewidth=0.5)

ax4.set_xlabel(r"$\theta_1$", fontsize=18, labelpad=15)
ax4.set_ylabel(r"$\theta_2$", fontsize=18, labelpad=15)
ax4.set_zlabel(r"$f(\theta)$", fontsize=18, labelpad=15)
ax4.set_title('(d) Gaussian 10D (Projection)', fontsize=20, pad=25, weight='bold')
ax4.view_init(elev=30, azim=45)

handles, labels = ax4.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.92, 0.92), fontsize=18,
           frameon=True, fancybox=True, shadow=True, ncol=1)

plt.tight_layout()

fig.savefig(MODE_PLOTS_DIR / "all_distributions_2x2.png", dpi=400, bbox_inches='tight', facecolor='white')
fig.savefig(MODE_PLOTS_DIR / "all_distributions_2x2.pdf", bbox_inches='tight', facecolor='white')
plt.show()
