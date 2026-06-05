import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.tri import Triangulation
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

IMAGE_SIZE = 1920
PIXELS_PER_MM = 20.0
PHYSICAL_SIZE_MM = IMAGE_SIZE / PIXELS_PER_MM

# 设置路径
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
tooth_labels = {
    'upper': {
        'central_incisor_left': 11,
        'central_incisor_right': 21,
        'first_molar_left': 16,
        'first_molar_right': 26
    },
    'lower': {
        'central_incisor_left': 31,
        'central_incisor_right': 41,
        'first_molar_left': 36,
        'first_molar_right': 46
    }
}

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    labels = np.array(data['labels']).reshape(-1)
    return labels

def determine_jaw_type_from_filename(filename):
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower:
        return 'lower'
    return 'upper'

def load_mesh(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None:
        mesh.compute_vertex_normals()
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
    return mesh

def find_tooth_keypoints(mesh, labels, mesh_path):
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]
    
    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        # 如果找不到特定牙齿，尝试退化逻辑（这里简化处理，实际需更健壮）
        raise ValueError("无法找到中切牙顶点")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]
    
    # 简单的最高点逻辑
    l_top = l_incisor_v[np.argmax(l_incisor_v[:, 1])]
    r_top = r_incisor_v[np.argmax(r_incisor_v[:, 1])]
    mid_point = (l_top + r_top) / 2

    l_molar_idx = np.where(labels == current_labels['first_molar_left'])[0]
    r_molar_idx = np.where(labels == current_labels['first_molar_right'])[0]

    if len(l_molar_idx) == 0 or len(r_molar_idx) == 0:
        raise ValueError("无法找到第一磨牙顶点")

    l_molar_point = vertices[l_molar_idx[np.argmax(vertices[l_molar_idx][:, 1])]]
    r_molar_point = vertices[r_molar_idx[np.argmax(vertices[r_molar_idx][:, 1])]]

    return mid_point, l_molar_point, r_molar_point

def calculate_plane_equation(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

def find_matching_json(base_name, json_folder):
    import re
    base_name_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for file in os.listdir(json_folder):
        if file.endswith('.json'):
            file_clean = re.sub(r'[^a-zA-Z0-9]', '', file).lower()
            if base_name_clean in file_clean:
                return os.path.join(json_folder, file)
    return None

def project_mesh_with_camera(mesh, plane_params, keypoints, labels=None, project_only_teeth=False, 
                             focal_length=500, camera_distance=200):
    """
    [修改后] 模拟相机拍摄的透视投影算法
    
    :param focal_length: 焦距 (单位近似为像素或毫米比率，越大视野越窄)
    :param camera_distance: 相机距离平面的距离 (mm)
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    
    # 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: {len(mesh.faces)} -> {len(faces)} 面")
    
    # --- 1. 定义相机坐标系 (View Matrix) ---
    # 相机位置：放置在平面中心沿法线方向向外 camera_distance 的位置
    # "另一侧"：通常法线指向牙齿上方（咬合面方向）。我们将相机放在上方往下看。
    # 为了稳健，我们确保相机在牙齿"上方" (Z值更大的一侧)
    
    # 构建解剖坐标系基向量
    origin = incisor # 以切牙点为中心
    z_axis_world = normal # 𬌗平面法线
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)

    # 相机参数
    camera_pos = origin + z_axis_world * camera_distance
    
    # --- 2. 世界坐标 -> 相机坐标变换 ---
    # 我们需要将所有点转换到以相机为原点，相机朝向为-Z轴的坐标系中
    # 向量：从相机指向顶点
    vec_cam_to_vertex = vertices - camera_pos
    
    # 投影到相机的基向量上
    # 相机看向 -z_axis_world 方向 (即向下看)
    # 相机右方向为 x_axis_world
    # 相机上方向为 y_axis_world
    
    # x_cam: 右侧距离
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    # y_cam: 上方距离
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    # z_cam: 深度 (距离相机的距离)。
    # 注意：我们看向 -Z_world，所以深度 = dot(vec, -Z_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world)
    
    # --- 3. 透视投影 (Perspective Projection) ---
    # 简单的针孔相机模型: u = f * x / z, v = f * y / z
    # 避免除以零或负深度 (在相机背后的点)
    valid_depth_mask = z_cam > 1.0 
    
    # 初始化投影坐标
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    projected_points_2d = np.column_stack((u_coords, v_coords))
    
    # --- 4. 背面剔除 (Back-face Culling) ---
    # 计算视线向量 (相机位置 - 面中心) 与 面法线的点积
    # 简化版：由于相机在正上方，近似等同于 face_normal dot camera_view_dir < 0
    # camera_view_dir 是 -z_axis_world
    # 所以 dot(face_normal, -z_axis_world) < 0  =>  dot(face_normal, z_axis_world) > 0
    face_dots = np.dot(face_normals, z_axis_world)
    
    # 保留面向相机的面 (法线向上)
    visible_mask = face_dots > -0.2 
    visible_faces = faces[visible_mask]
    
    # --- 5. 深度排序 (Painter's Algorithm) ---
    # 计算每个面的平均深度 (距离相机的距离)
    d0 = z_cam[visible_faces[:, 0]]
    d1 = z_cam[visible_faces[:, 1]]
    d2 = z_cam[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    # 排序：从远到近画 (深度大的先画) -> argsort 默认从小到大，所以我们要逆序
    sort_indices = np.argsort(face_depths)[::-1]
    
    sorted_faces = visible_faces[sort_indices]
    sorted_depths = face_depths[sort_indices]
    
    # 保存 Z坐标 用于生成深度图 (这里 Z 即为距离相机的距离)
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'depths': sorted_depths,
        'vertex_depths': z_cam # 所有顶点的深度值
    }

def generate_perspective_depth_map(projection_result, output_path, dpi=600):
    """
    生成基于相机距离的深度图
    """
    points_2d = projection_result['points_2d']
    vertex_depths = projection_result['vertex_depths']
    faces = projection_result['faces']

    x = points_2d[:, 0]
    y = points_2d[:, 1]
    z = vertex_depths # 距离相机的距离

    # 1. 计算深度范围
    # 只要当前可见面的顶点深度
    active_indices = np.unique(faces)
    active_z = z[active_indices]
    
    # 自动计算范围
    # 近处 (牙尖): 深度值小 -> 颜色应该亮 (或暗，取决于习惯，通常深度图 近=黑/暗 远=白/亮，或者反过来)
    # 这里我们设定：近 (High features) = 白/亮，远 (Low/Gums) = 黑/暗
    # 但原始数据是距离：近=小值，远=大值。
    # 所以我们需要反转颜色映射，或者反转数值。
    
    z_min = np.percentile(active_z, 1) # 最近点 (牙尖)
    z_max = np.percentile(active_z, 99) # 最远点 (牙龈)
    
    print(f"相机深度范围: {z_min:.2f}mm (近) - {z_max:.2f}mm (远)")

    # 2. 绘图
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    ax.set_facecolor('black')

    triang = Triangulation(x, y, triangles=faces)

    # Gouraud Shading
    # cmap='gray_r' (Reverse Gray): 小值(近)变白，大值(远)变黑。
    # 这样牙尖(离相机近)是白的，牙龈深处是黑的，符合高度图的直觉。
    collection = ax.tripcolor(triang, z, shading='gouraud', cmap='gray_r', 
                             vmin=z_min, vmax=z_max, rasterized=True)

    # 3. 设置视野
    # 自动裁剪到内容区域
    active_x = x[active_indices]
    active_y = y[active_indices]
    
    # 增加边距确保不贴边
    x_range = active_x.max() - active_x.min()
    y_range = active_y.max() - active_y.min()
    margin = max(x_range, y_range) * 0.05
    
    ax.set_xlim(active_x.min() - margin, active_x.max() + margin)
    ax.set_ylim(active_y.min() - margin, active_y.max() + margin)

    ax.set_aspect('equal')
    plt.axis('off')

    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()
    
    print(f"透视深度图已保存: {output_path}")

def _normalize_label_count(labels, vertex_count):
    labels = np.asarray(labels).reshape(-1)
    if len(labels) == vertex_count:
        return labels

    print(f"Warning: label count ({len(labels)}) != vertex count ({vertex_count}); padding/truncating labels")
    normalized = np.zeros(vertex_count, dtype=labels.dtype if len(labels) else np.int32)
    usable = min(len(labels), vertex_count)
    if usable > 0:
        normalized[:usable] = labels[:usable]
    return normalized

def project_aligned_tooth_orthographic(mesh, labels):
    """Project an already-aligned dental mesh orthographically onto the XY plane."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
    labels = _normalize_label_count(labels, len(vertices))

    tooth_vertex_mask = labels != 0
    tooth_face_mask = np.any(tooth_vertex_mask[faces], axis=1)
    faces = faces[tooth_face_mask]
    face_normals = face_normals[tooth_face_mask]
    print(f"Tooth-label filter: {len(mesh.faces)} -> {len(faces)} faces")

    if len(faces) == 0:
        raise ValueError("No tooth faces found from labels != 0")

    view_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    visible_mask = (face_normals @ view_normal) > -0.2
    visible_faces = faces[visible_mask]
    if len(visible_faces) == 0:
        visible_faces = faces
        print("Warning: no front-facing tooth faces after culling; using all tooth faces")

    active_indices = np.unique(visible_faces)
    active_xy = vertices[active_indices, :2]
    center_xy = np.array(
        [
            (float(np.min(active_xy[:, 0])) + float(np.max(active_xy[:, 0]))) / 2.0,
            (float(np.min(active_xy[:, 1])) + float(np.max(active_xy[:, 1]))) / 2.0,
        ],
        dtype=np.float64,
    )

    return {
        "points_xy_mm": vertices[:, :2],
        "vertex_depth_mm": vertices[:, 2],
        "faces": visible_faces,
        "center_xy_mm": center_xy,
        "tooth_vertex_count": int(np.count_nonzero(tooth_vertex_mask)),
        "tooth_face_count": int(len(faces)),
        "visible_face_count": int(len(visible_faces)),
    }

def rasterize_orthographic_depth_zbuffer(projection_result, image_size=IMAGE_SIZE, physical_size_mm=PHYSICAL_SIZE_MM):
    points_xy = projection_result["points_xy_mm"]
    vertex_depth = projection_result["vertex_depth_mm"].astype(np.float32)
    faces = projection_result["faces"]
    center_xy = projection_result["center_xy_mm"]

    half = physical_size_mm / 2.0
    min_x = center_xy[0] - half
    max_y = center_xy[1] + half

    px = (points_xy[:, 0] - min_x) / physical_size_mm * (image_size - 1)
    py = (max_y - points_xy[:, 1]) / physical_size_mm * (image_size - 1)

    z_buffer = np.full((image_size, image_size), -np.inf, dtype=np.float32)
    depth_buffer = np.full((image_size, image_size), np.nan, dtype=np.float32)
    clipped_faces = 0

    for idx, face in enumerate(faces):
        if idx % 10000 == 0 and idx > 0:
            print(f"Rasterizing: {idx}/{len(faces)} faces")

        i0, i1, i2 = face
        x0, y0, z0 = px[i0], py[i0], vertex_depth[i0]
        x1, y1, z1 = px[i1], py[i1], vertex_depth[i1]
        x2, y2, z2 = px[i2], py[i2], vertex_depth[i2]

        xmin = max(0, int(np.floor(min(x0, x1, x2))))
        xmax = min(image_size - 1, int(np.ceil(max(x0, x1, x2))))
        ymin = max(0, int(np.floor(min(y0, y1, y2))))
        ymax = min(image_size - 1, int(np.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax:
            clipped_faces += 1
            continue

        xs = np.arange(xmin, xmax + 1, dtype=np.float32)
        ys = np.arange(ymin, ymax + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-10:
            continue

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not np.any(inside):
            continue

        z_interp = w0 * z0 + w1 * z1 + w2 * z2
        region = z_buffer[ymin:ymax + 1, xmin:xmax + 1]
        update_mask = inside & (z_interp > region)
        if not np.any(update_mask):
            continue

        region[update_mask] = z_interp[update_mask]
        z_buffer[ymin:ymax + 1, xmin:xmax + 1] = region
        depth_region = depth_buffer[ymin:ymax + 1, xmin:xmax + 1]
        depth_region[update_mask] = z_interp[update_mask]
        depth_buffer[ymin:ymax + 1, xmin:xmax + 1] = depth_region

    return depth_buffer, clipped_faces

def generate_orthographic_tooth_depth_map(
    projection_result,
    output_path,
    image_size=IMAGE_SIZE,
    physical_size_mm=PHYSICAL_SIZE_MM,
    pixels_per_mm=PIXELS_PER_MM,
):
    """Write a fixed-scale pure dental orthographic depth map and metadata."""
    depth_buffer, clipped_faces = rasterize_orthographic_depth_zbuffer(
        projection_result,
        image_size=image_size,
        physical_size_mm=physical_size_mm,
    )
    valid_mask = np.isfinite(depth_buffer)
    if not np.any(valid_mask):
        raise ValueError("No visible tooth pixels were rasterized")

    valid_depth = depth_buffer[valid_mask]
    depth_min = float(np.nanpercentile(valid_depth, 1))
    depth_max = float(np.nanpercentile(valid_depth, 99))
    if not np.isfinite(depth_min) or not np.isfinite(depth_max) or depth_max <= depth_min:
        depth_min = float(np.nanmin(valid_depth))
        depth_max = float(np.nanmax(valid_depth))

    normalized = np.zeros(depth_buffer.shape, dtype=np.float32)
    if depth_max > depth_min:
        normalized[valid_mask] = np.clip(
            (depth_buffer[valid_mask] - depth_min) / (depth_max - depth_min),
            0.0,
            1.0,
        )

    depth_png = (normalized * 65535.0).astype(np.uint16)
    Image.fromarray(depth_png, mode="I;16").save(output_path)

    base, _ = os.path.splitext(output_path)
    npy_path = f"{base}_mm.npy"
    meta_path = f"{base}_meta.json"
    np.save(npy_path, depth_buffer)

    metadata = {
        "projection": "orthographic_aligned_xy",
        "image_size": [int(image_size), int(image_size)],
        "physical_size_mm": float(physical_size_mm),
        "pixels_per_mm": float(pixels_per_mm),
        "pixel_spacing_mm": float(physical_size_mm) / float(image_size),
        "axis_mapping": {
            "image_x": "aligned +X / -X",
            "image_y": "aligned +Y / -Y",
            "depth": "aligned +Z, larger value is closer to camera",
        },
        "tooth_label_rule": "labels != 0",
        "face_filter": "keep faces with any tooth-labeled vertex",
        "tooth_vertex_count": projection_result["tooth_vertex_count"],
        "tooth_face_count": projection_result["tooth_face_count"],
        "visible_face_count": projection_result["visible_face_count"],
        "clipped_face_count": int(clipped_faces),
        "valid_pixel_count": int(np.count_nonzero(valid_mask)),
        "center_xy_mm": [float(v) for v in projection_result["center_xy_mm"]],
        "depth_min_mm": float(np.nanmin(valid_depth)),
        "depth_max_mm": float(np.nanmax(valid_depth)),
        "png_window_min_mm": depth_min,
        "png_window_max_mm": depth_max,
        "png_encoding": "uint16 normalized, larger value is closer to camera",
        "raw_depth_file": os.path.basename(npy_path),
        "raw_depth_units": "mm",
        "raw_depth_background": "NaN",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Orthographic tooth depth saved: {output_path}")
    print(f"Raw depth saved: {npy_path}")
    print(f"Metadata saved: {meta_path}")

def main():
    print("===== OBJ模型正交牙列深度图生成工具 (固定尺度) =====")
    
    try:
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"目录不存在: {ALIGNED_MESHES_DIR}")

        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到OBJ文件")

        # 简单的文件选择逻辑
        selected_obj = obj_files[0] # 默认选第一个，为了演示
        print("可用的3D模型文件:")
        for i, obj_file in enumerate(obj_files, 1):
            print(f"{i}. {obj_file}")
            
        while True:
            try:
                txt = input("请输入编号 (默认1): ")
                if txt.strip() == "":
                    choice = 0
                else:
                    choice = int(txt) - 1
                
                if 0 <= choice < len(obj_files):
                    selected_obj = obj_files[choice]
                    break
            except: pass

        base_name = os.path.splitext(selected_obj)[0]
        json_path = find_matching_json(base_name, RESULT_DIR)
        
        # 如果找不到JSON，手动选择
        if not json_path:
            jsons = [f for f in os.listdir(RESULT_DIR) if f.endswith('.json')]
            if jsons:
                print("未自动匹配到JSON，请选择:")
                for i, f in enumerate(jsons, 1): print(f"{i}. {f}")
                json_path = os.path.join(RESULT_DIR, jsons[int(input("编号: "))-1])

        print(f"处理: {selected_obj}")
        
        mesh = load_mesh(os.path.join(ALIGNED_MESHES_DIR, selected_obj))
        labels = load_segmentation_result(json_path)

        print(
            f"\nOrthographic tooth-only depth: "
            f"{IMAGE_SIZE}x{IMAGE_SIZE}, {PIXELS_PER_MM:g} px/mm, "
            f"view={PHYSICAL_SIZE_MM:g}mm"
        )

        proj_result = project_aligned_tooth_orthographic(mesh, labels)
        output_file = os.path.join(JAWPLANE_DIR, f"{base_name}_depth.png")
        generate_orthographic_tooth_depth_map(
            proj_result,
            output_file,
            image_size=IMAGE_SIZE,
            physical_size_mm=PHYSICAL_SIZE_MM,
            pixels_per_mm=PIXELS_PER_MM,
        )

        print("\n===== Done =====")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
