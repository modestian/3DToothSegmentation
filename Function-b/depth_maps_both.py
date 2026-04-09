#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
深度图生成工具 (Z-Buffer版)
功能：
1. 加载旋转后的牙列模型和无牙颌模型
2. 使用正交投影，保持模型相对大小关系
3. 使用 Z-Buffer 光栅化生成无黑线的深度图
4. 输出图片与纹理投影图坐标系一致、视野一致
"""

import numpy as np
import trimesh
import os
import json
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALIGNED_MESHES_DIR = os.path.join(PROJECT_ROOT, 'AlignedMeshes')
RESULT_DIR = os.path.join(PROJECT_ROOT, 'ResultJson')
JAWPLANE_DIR = os.path.join(PROJECT_ROOT, 'JawPlaneOutput')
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

def determine_jaw_type_from_filename(filename):
    """根据文件名确定颌骨类型"""
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower or 'top' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower or 'bottom' in filename_lower:
        return 'lower'
    else:
        return 'upper'

def list_files_in_directory(directory, extensions):
    """列出指定目录中所有符合扩展名的文件"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"目录不存在，已创建: {directory}")
        return []
    
    matched_files = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext in extensions:
                matched_files.append(file)
    # 按文件名字母顺序排序
    matched_files.sort()
    return matched_files

def select_file(title="选择文件", directory=None, filetypes=[("所有文件", "*.*")]):
    """从指定目录列出的文件中选择"""
    extensions = []
    for _, pattern in filetypes:
        if pattern.startswith("*"):
            extensions.append(pattern[1:].lower())
    if not extensions: extensions = ["*"]
    
    files = list_files_in_directory(directory, extensions)
    if not files:
        print(f"{directory}目录中没有找到符合要求的文件")
        return None
    
    print(f"\n{title}：")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file}")
    
    while True:
        try:
            choice = input(f"请输入选择的编号 (1-{len(files)}): ").strip()
            if not choice: return None
            index = int(choice) - 1
            if 0 <= index < len(files):
                selected_file = os.path.join(directory, files[index])
                print(f"选择了: {selected_file}")
                return selected_file
            else:
                print("无效的编号")
        except ValueError:
            print("请输入有效的数字")

def load_mesh(file_path):
    """加载OBJ模型"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {file_path}")
    
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
    return mesh

def load_segmentation_result(json_path):
    """加载分割结果"""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    labels = np.array(data['labels']).reshape(-1)
    print(f"成功加载分割结果: {json_path}")
    return labels

def find_tooth_keypoints(mesh, labels, mesh_path):
    """寻找构建坐标系的关键点"""
    vertices = mesh.vertices
    jaw_type = determine_jaw_type_from_filename(mesh_path)
    current_labels = tooth_labels[jaw_type]

    l_incisor_idx = np.where(labels == current_labels['central_incisor_left'])[0]
    r_incisor_idx = np.where(labels == current_labels['central_incisor_right'])[0]

    if len(l_incisor_idx) == 0 or len(r_incisor_idx) == 0:
        raise ValueError("无法找到中切牙顶点，请检查分割结果")

    l_incisor_v = vertices[l_incisor_idx]
    r_incisor_v = vertices[r_incisor_idx]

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
    """计算平面方程"""
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

# -------------------------------------------------------------------------
# 投影核心逻辑 (修复：确保与Code 2的坐标系和算法完全一致)
# -------------------------------------------------------------------------

def project_mesh_for_depth_orthographic(mesh, plane_params, keypoints, labels=None, project_only_teeth=False,
                                        scale=20.0):
    """
    基于正交投影的深度计算
    参数：scale = 20.0 像素/mm (1mm对应20像素)
    投影方向：沿𬌗平面法线方向，相机在平面另一侧
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints

    vertices = mesh.vertices
    faces = mesh.faces.copy()
    face_normals = mesh.face_normals.copy()

    # 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: {len(mesh.faces)} -> {len(faces)} 面")

    # --- 1. 构建解剖学局部坐标系 ---
    # 原点设为切牙中点
    origin = incisor
    
    # Z轴：𬌗平面法线 (指向相机方向，即上方)
    z_axis_world = normal / np.linalg.norm(normal)
    
    # Y轴：从切牙指向磨牙中点 (前后方向)
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    # 正交化Y轴：确保Y垂直于Z
    y_axis_world = y_axis_rough - np.dot(y_axis_rough, z_axis_world) * z_axis_world
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)
    
    # X轴：由右手定则确定 (Y x Z = X)，即左右方向
    x_axis_world = np.cross(y_axis_world, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)

    # --- 2. 正交投影 (Orthographic Projection) ---
    # 将顶点坐标变换到以origin为原点的局部坐标系，然后投影
    vertices_centered = vertices - origin
    
    # 投影到XY平面 (正交投影)
    u_coords = np.dot(vertices_centered, x_axis_world) * scale
    v_coords = np.dot(vertices_centered, y_axis_world) * scale

    # 计算深度 (沿Z轴的距离，用于深度图显示)
    # 使用中心化后的顶点
    # z_axis_world 指向相机(上方)，牙尖靠近相机有较大的Z值，深处Z值较小
    z_depth = np.dot(vertices_centered, z_axis_world)

    projected_points_2d = np.column_stack((u_coords, v_coords))

    # --- 3. 背面剔除 ---
    face_dots = np.dot(face_normals, z_axis_world)
    visible_mask = face_dots > -0.2  # 放宽阈值，与纹理投影代码一致
    visible_faces = faces[visible_mask]

    # --- 4. 深度排序 ---
    d0 = z_depth[visible_faces[:, 0]]
    d1 = z_depth[visible_faces[:, 1]]
    d2 = z_depth[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0

    sort_indices = np.argsort(face_depths)[::-1]  # 从远到近

    sorted_faces = visible_faces[sort_indices]

    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'vertex_depths': z_depth
    }

def rasterize_depth_zbuffer(points_2d, vertex_depths, faces, fixed_limits, image_size=1920):
    """
    Z-Buffer 软件光栅化深度图
    - 每个像素只保留最近（Z最大）的三角形片元
    - Gouraud Shading：通过重心坐标插值顶点深度
    - 无黑线：正确处理遮挡关系
    - 保持纵横比：与 matplotlib 的 set_aspect('equal') 行为一致
    """
    min_x, max_x, min_y, max_y = fixed_limits

    # fixed_limits 是正方形，边长为 max_x - min_x = max_y - min_y
    # 与 matplotlib 的 set_xlim/set_ylim 行为一致
    side_length = max_x - min_x
    
    print(f"    fixed_limits: X=[{min_x:.1f}, {max_x:.1f}], Y=[{min_y:.1f}, {max_y:.1f}]")
    print(f"    side_length: {side_length:.1f}, image_size: {image_size}")
    
    # 坐标到像素的映射：[min_x, max_x] -> [0, image_size]
    # 这与 matplotlib 的行为完全一致
    px = (points_2d[:, 0] - min_x) / side_length * image_size
    py = (points_2d[:, 1] - min_y) / side_length * image_size
    pz = vertex_depths.astype(np.float32)

    z_buffer = np.full((image_size, image_size), -np.inf, dtype=np.float32)

    total_faces = len(faces)
    for idx, face in enumerate(faces):
        if idx % 5000 == 0:
            print(f"    光栅化进度: {idx}/{total_faces} ({100*idx/total_faces:.1f}%)")
        
        i0, i1, i2 = face
        x0, y0, z0 = px[i0], py[i0], pz[i0]
        x1, y1, z1 = px[i1], py[i1], pz[i1]
        x2, y2, z2 = px[i2], py[i2], pz[i2]

        xmin = max(0, int(np.floor(min(x0, x1, x2))))
        xmax = min(image_size - 1, int(np.ceil(max(x0, x1, x2))))
        ymin = max(0, int(np.floor(min(y0, y1, y2))))
        ymax = min(image_size - 1, int(np.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax:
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
        region[update_mask] = z_interp[update_mask]
        z_buffer[ymin:ymax + 1, xmin:xmax + 1] = region

    return z_buffer

def generate_aligned_depth_map(projection_result, output_path, fixed_limits, image_size=1920):
    """
    生成深度图（Z-Buffer 版，无黑线伪影）
    保持正交投影和比例关系不变
    """
    points_2d = projection_result['points_2d']
    vertex_depths = projection_result['vertex_depths']
    faces = projection_result['faces']

    # 与 matplotlib 版本一致：基于顶点深度计算范围
    active_indices = np.unique(faces)
    active_z = vertex_depths[active_indices]
    z_min = np.percentile(active_z, 1)
    z_max = np.percentile(active_z, 99)
    print(f"  -> 深度范围: {z_min:.2f} (远/黑) - {z_max:.2f} (近/白)")

    print("  -> 正在进行 Z-Buffer 光栅化...")
    z_buffer = rasterize_depth_zbuffer(
        points_2d, vertex_depths, faces, fixed_limits, image_size
    )

    valid_mask = np.isfinite(z_buffer)
    if not np.any(valid_mask):
        print("  警告：没有可见像素！")
        return

    # 使用与 matplotlib 版本相同的深度范围进行归一化
    depth_norm = np.zeros((image_size, image_size), dtype=np.uint8)
    if z_max > z_min:
        normalized = np.clip((z_buffer - z_min) / (z_max - z_min), 0, 1)
        depth_norm[valid_mask] = (normalized[valid_mask] * 255).astype(np.uint8)

    depth_norm = np.flipud(depth_norm)

    img = Image.fromarray(depth_norm, mode='L')
    img.save(output_path)
    print(f"  -> 深度图已保存: {output_path} ({image_size}x{image_size}px)")

def main():
    print("===== 深度图生成工具 (正交投影版) =====")
    print("功能：生成与纹理投影图坐标系完全一致的深度图")
    print("      (白色=近/牙尖, 黑色=远/牙龈, 背景=黑)")
    print("参数：输出1920x1920像素，比例尺 1mm = 20像素")
    print()
    
    try:
        # 1. 选择牙列模型
        tooth_file = select_file(
            title="选择牙列模型 (tooth aligned)",
            directory=ALIGNED_MESHES_DIR,
            filetypes=[("OBJ模型文件", "*.obj"), ("所有文件", "*.*")]
        )
        if not tooth_file: return
        
        # 2. 选择无牙颌模型
        eden_file = select_file(
            title="选择无牙颌模型 (eden aligned)",
            directory=ALIGNED_MESHES_DIR,
            filetypes=[("OBJ模型文件", "*.obj"), ("所有文件", "*.*")]
        )
        if not eden_file: return
        
        # 3. 选择标签文件
        labels_file = select_file(
            title="选择牙列模型的标签文件",
            directory=RESULT_DIR,
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        if not labels_file: return
        
        # 4. 加载模型
        print("\n正在处理模型...")
        tooth_mesh = load_mesh(tooth_file)
        eden_mesh = load_mesh(eden_file)
        
        # 5. 加载标签
        labels = load_segmentation_result(labels_file)
        if len(labels) != len(tooth_mesh.vertices):
            print(f"警告: 牙列模型顶点数({len(tooth_mesh.vertices)}) != 标签数({len(labels)})")
            labels = labels[:min(len(tooth_mesh.vertices), len(labels))]
        
        # 6. 计算关键点
        print("\n正在计算关键点...")
        keypoints = find_tooth_keypoints(tooth_mesh, labels, tooth_file)
        p1, p2, p3 = keypoints
        
        # 7. 计算平面
        print("\n正在计算平面...")
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        plane_params = (a, b, c, d, normal)
        print(f"𬌗平面法线: {normal}")
        
        # 8. 固定投影范围：只投影牙列
        project_only_teeth = True
        print("\n投影范围: 只投影牙列")
        
        # 设置正交投影参数
        scale = 20.0  # 1mm = 20像素
        image_size = 1280  # 输出图像尺寸

        # 9. 执行正交投影计算
        print("\n正在计算牙列模型投影数据 (正交)...")
        tooth_res = project_mesh_for_depth_orthographic(
            tooth_mesh, plane_params, keypoints, labels, project_only_teeth,
            scale=scale
        )

        print("\n正在计算无牙颌模型投影数据 (正交)...")
        eden_res = project_mesh_for_depth_orthographic(
            eden_mesh, plane_params, keypoints, None, False,
            scale=scale
        )
        
        # 10. 计算统一坐标边界 - 只基于牙列模型，确保牙列大小始终一致
        print("\n计算统一坐标边界 (仅基于牙列模型)...")
        
        def get_bounds(res):
            pts = res['points_2d'][res['faces']] 
            pts_flat = pts.reshape(-1, 2)
            if len(pts_flat) == 0: return 0, 0, 0, 0
            return pts_flat[:,0].min(), pts_flat[:,0].max(), pts_flat[:,1].min(), pts_flat[:,1].max()
            
        # 只使用牙列模型的边界，确保牙列大小始终一致
        t_min_x, t_max_x, t_min_y, t_max_y = get_bounds(tooth_res)
        
        # 不再考虑无牙颌边界，保证牙列大小固定
        # e_min_x, e_max_x, e_min_y, e_max_y = get_bounds(eden_res)
        
        # 只使用牙列边界
        global_min_x = t_min_x
        global_max_x = t_max_x
        global_min_y = t_min_y
        global_max_y = t_max_y
        
        # 强制正方形 (以长边为准)
        center_x = (global_min_x + global_max_x) / 2
        center_y = (global_min_y + global_max_y) / 2
        
        width = global_max_x - global_min_x
        height = global_max_y - global_min_y
        
        max_side = max(width, height)
        margin = max_side * 0.05  # 5% 边距
        
        half_side = (max_side / 2) + margin
        
        fixed_limits = (
            center_x - half_side, center_x + half_side,
            center_y - half_side, center_y + half_side
        )
        
        print(f"全局边界: Center=({center_x:.1f}, {center_y:.1f}), Size={half_side*2:.1f}")
        
        # 11. 生成深度图
        print("\n正在绘制图像...")
        base_name = os.path.splitext(os.path.basename(tooth_file))[0].replace('_aligned', '')

        tooth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_tooth_depth.png")
        generate_aligned_depth_map(tooth_res, tooth_output, fixed_limits, image_size=image_size)

        eden_output = os.path.join(JAWPLANE_DIR, f"{base_name}_eden_depth.png")
        generate_aligned_depth_map(eden_res, eden_output, fixed_limits, image_size=image_size)

        print("\n===== 深度图生成完成 =====")
        print(f"1. {tooth_output}")
        print(f"2. {eden_output}")
        print(f"图像尺寸: {image_size}x{image_size} 像素")
        print(f"比例尺: 1mm = {scale} 像素")
        print("提示：这两张图与纹理投影图 (Projection) 具有完全相同的尺寸和视野，可以直接叠加。")
        
    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()