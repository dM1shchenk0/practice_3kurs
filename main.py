import numpy as np
import cv2
import open3d as o3d
from scipy.ndimage import median_filter

# =========================
# ПАРАМЕТРЫ КАМЕРЫ / ФАЙЛА
# =========================
file_path = 'data/background1.depth'
width, height = 640, 480

fov_h = np.deg2rad(70.0)
fov_v = np.deg2rad(50.0)
fx = (width / 2) / np.tan(fov_h / 2)
fy = (height / 2) / np.tan(fov_v / 2)
cx = (width - 1) / 2.0
cy = (height - 1) / 2.0

min_range_mm, max_range_mm = 300, 4500
mm2m = 1.0 / 1000.0

# =========================
# НАСТРОЙКИ ФИЛЬТРАЦИИ
# =========================
median_ksize = 3
bilateral_d = 5
bilateral_sigma_color = 60
bilateral_sigma_space = 60
flying_kernel = 3
flying_mad_scale = 3.5
hole_close_kernel = 3

# =========================
# НАСТРОЙКИ ОБЛАКА И МЕША
# =========================
voxel_size = 0.0075
nb_neighbors = 30
std_ratio = 2.0
rad_outlier_radius = 0.04
rad_outlier_min_pts = 16

nn_radius = 0.015
nn_max_nn = 50

poisson_depth = 10
trim_low_quantile = 0.05
alpha_multiplier = 1.5

# =========================
# 1) ЧТЕНИЕ DEPTH (мм)
# =========================
depth = np.fromfile(file_path, dtype=np.uint16)
assert depth.size == width * height, "Неверный размер .depth"
depth = depth.reshape((height, width))
valid = (depth >= min_range_mm) & (depth <= max_range_mm)

# =========================
# 2) ФИЛЬТРАЦИЯ
# =========================
depth_f = median_filter(depth, size=median_ksize)
depth32 = depth_f.astype(np.float32)
depth32 = cv2.bilateralFilter(depth32, d=bilateral_d,
                              sigmaColor=bilateral_sigma_color,
                              sigmaSpace=bilateral_sigma_space)

# подавление «летающих пикселей» по локальной MAD
k = flying_kernel
pad = k // 2
depth_pad = np.pad(depth32, pad, mode='edge')
clean = depth32.copy()
for y in range(height):
    for x in range(width):
        if not valid[y, x]:
            continue
        roi = depth_pad[y:y+k, x:x+k]
        med = np.median(roi)
        mad = np.median(np.abs(roi - med)) + 1e-6
        if np.abs(depth32[y, x] - med) > flying_mad_scale * mad:
            clean[y, x] = med
depth32 = clean

valid = (depth32 >= min_range_mm) & (depth32 <= max_range_mm)
mask_u8 = (valid.astype(np.uint8) * 255)
mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hole_close_kernel, hole_close_kernel)))
valid = mask_u8 > 0
depth_m = depth32 * mm2m
depth_m[~valid] = 0.0

# =========================
# 3) ПРОЕКЦИЯ В ОБЛАКО (X,Y,Z)
# =========================
u_grid, v_grid = np.meshgrid(np.arange(width), np.arange(height))
Z = depth_m[valid]
X = (u_grid[valid] - cx) * Z / fx
Y = (v_grid[valid] - cy) * Z / fy

points = np.column_stack((X, Y, Z))
pcd_raw = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))  # RAW облако
pcd = pcd_raw.voxel_down_sample(voxel_size=voxel_size)

# =========================
# 4) ОЧИСТКА ОБЛАКА
# =========================
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
pcd, _ = pcd.remove_radius_outlier(nb_points=rad_outlier_min_pts, radius=rad_outlier_radius)

pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=nn_radius, max_nn=nn_max_nn))
pcd.orient_normals_consistent_tangent_plane(k=10)

# =========================
# 5) РЕКОНСТРУКЦИЯ (POISSON)
# =========================
print("[INFO] Poisson reconstruction…")
mesh_pois, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=poisson_depth)
dens = np.asarray(dens)
mask_keep = dens > np.quantile(dens, trim_low_quantile)
mesh_pois.remove_vertices_by_mask(~mask_keep)

# --- Mesh cleaning (Open3D совместимый) ---
mesh_pois = mesh_pois.remove_unreferenced_vertices()
mesh_pois = mesh_pois.remove_degenerate_triangles()
mesh_pois = mesh_pois.remove_duplicated_triangles()
mesh_pois = mesh_pois.remove_duplicated_vertices()
mesh_pois = mesh_pois.remove_non_manifold_edges()
mesh_pois = mesh_pois.filter_smooth_taubin(number_of_iterations=10)
mesh_pois.compute_vertex_normals()

# =========================
# 6) РЕКОНСТРУКЦИЯ (ALPHA SHAPE)
# =========================
def auto_alpha_from_cloud(cloud, k=12, mult=alpha_multiplier):
    pcd_kdtree = o3d.geometry.KDTreeFlann(cloud)
    dists = []
    pts = np.asarray(cloud.points)
    step = max(1, len(pts) // 8000)
    for i in range(0, len(pts), step):
        _, idx, dist2 = pcd_kdtree.search_knn_vector_3d(cloud.points[i], k)
        if len(dist2) > 1:
            d = np.sqrt(dist2[-1])
            dists.append(d)
    return float(np.mean(dists) * mult) if dists else 0.02

alpha = auto_alpha_from_cloud(pcd)
mesh_alpha = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
mesh_alpha.compute_vertex_normals()

# =========================
# 7) СОХРАНЕНИЕ / ВИЗУАЛИЗАЦИЯ
# =========================
o3d.io.write_point_cloud("point_cloud_raw.ply", pcd_raw)
o3d.io.write_point_cloud("point_cloud_processed.ply", pcd)
o3d.io.write_triangle_mesh("mesh_poisson.obj", mesh_pois)
o3d.io.write_triangle_mesh("mesh_alpha.obj", mesh_alpha)

print("Открываю RAW облако")
o3d.visualization.draw_geometries([pcd_raw])
print("Открываю обработанное облако + Poisson mesh")
o3d.visualization.draw_geometries([pcd, mesh_pois])
print("Открываю обработанное облако + Alpha-shape mesh")
o3d.visualization.draw_geometries([pcd, mesh_alpha])
