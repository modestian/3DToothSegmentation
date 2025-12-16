#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法线图生成工具 (透视+光滑渲染+双模型对齐)
功能：
1. 加载牙列模型和无牙颌模型
2. 使用透视投影 (Perspective Projection, Focal=800, Dist=200)
3. 将法线转换到相机空间 (Camera Space)，生成标准法线图 (正对=蓝)
4. 使用顶点法线插值 (Vertex Normal Interpolation) 实现光滑渲染
5. 确保输出图片与深度图、纹理图坐标完全一致，可重叠
"""

import numpy as np
import trimesh
import os
import json
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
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
    filename_lower = filename.lower()
    if 'upper' in filename_lower or 'maxilla' in filename_lower or 'top' in filename_lower:
        return 'upper'
    elif 'lower' in filename_lower or 'mandible' in filename_lower or 'bottom' in filename_lower:
        return 'lower'
    else:
        return 'upper'

def list_files_in_directory(directory, extensions):
    if not os.path.exists(directory):
        os.makedirs(directory)
        return []
    matched_files = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext in extensions:
                matched_files.append(file)
    return matched_files

def select_file(title="选择文件", directory=None, filetypes=[("所有文件", "*.*")]):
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
    """加载OBJ模型 (确保法线存在)"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # maintain_order=True 很重要，保证顶点索引与标签对应
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {os.path.basename(file_path)}")
    
    # 强制重新计算顶点法线 (用于光滑渲染)
    if not hasattr(mesh, 'vertex_normals') or mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
    
    # 计算面法线 (用于剔除)
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.compute_face_normals()
        
    return mesh

def load_segmentation_result(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"分割结果文件不存在: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    labels = np.array(data['labels']).reshape(-1)
    print(f"成功加载分割结果: {os.path.basename(json_path)}")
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
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

# -------------------------------------------------------------------------
# 法线投影核心逻辑 (透视 + 坐标旋转 + 顶点插值)
# -------------------------------------------------------------------------

def project_mesh_for_smooth_normals(mesh, plane_params, keypoints, labels=None, project_only_teeth=False,
                                    focal_length=800, camera_distance=200):
    """
    计算用于渲染光滑法线图的数据
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces.copy()
    face_normals = mesh.face_normals.copy()
    vertex_normals = mesh.vertex_normals.copy() # 获取顶点法线
    
    # 1. 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"  牙列过滤: {len(mesh.faces)} -> {len(faces)} 面")
    
    # --- 2. 构建相机坐标系基向量 (与深度图代码一致) ---
    origin = incisor 
    z_axis_world = normal # 𬌗平面法线 (Up Vector in Mesh, Z axis for View)
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)

    # --- 3. 几何投影 (World -> Camera 2D) ---
    camera_pos = origin + z_axis_world * camera_distance
    vec_cam_to_vertex = vertices - camera_pos
    
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world) # 深度
    
    # 透视除法
    valid_depth_mask = z_cam > 1.0 
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    projected_points_2d = np.column_stack((u_coords, v_coords))
    
    # --- 4. 法线旋转 (World Normal -> Camera Space Normal) ---
    # 我们需要将法线旋转到相机视角下，以便颜色正确映射。
    # 如果法线指向 z_axis_world (正对相机)，转换后应该是 (0, 0, 1) -> 蓝色
    
    # 计算相对于相机基向量的投影分量
    # Screen X 对应 x_axis_world
    nx_screen = np.dot(vertex_normals, x_axis_world)
    # Screen Y 对应 y_axis_world
    ny_screen = np.dot(vertex_normals, y_axis_world)
    # Screen Z (Out) 对应 z_axis_world (因为 z_axis_world 指向相机)
    nz_screen = np.dot(vertex_normals, z_axis_world)
    
    # 组合成新的法线向量 (N x 3)
    rotated_vertex_normals = np.column_stack((nx_screen, ny_screen, nz_screen))
    
    # --- 5. 背面剔除 ---
    # 使用面法线判断可见性
    face_dots = np.dot(face_normals, z_axis_world)
    visible_mask = face_dots > -0.2 
    visible_faces = faces[visible_mask]
    
    # --- 6. 深度排序 ---
    d0 = z_cam[visible_faces[:, 0]]
    d1 = z_cam[visible_faces[:, 1]]
    d2 = z_cam[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    sort_indices = np.argsort(face_depths)[::-1] # 远 -> 近
    sorted_faces = visible_faces[sort_indices]
    
    # --- 7. 计算每个面的颜色 (插值平滑) ---
    # 获取排序后的三角形顶点的旋转后法线
    n_v1 = rotated_vertex_normals[sorted_faces[:, 0]]
    n_v2 = rotated_vertex_normals[sorted_faces[:, 1]]
    n_v3 = rotated_vertex_normals[sorted_faces[:, 2]]
    
    # 对每个三角形的三个顶点法线取平均值
    smooth_face_normals = (n_v1 + n_v2 + n_v3) / 3.0
    
    # 归一化 (防止插值后长度变短)
    norms = np.linalg.norm(smooth_face_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0 # 防止除零
    smooth_face_normals = smooth_face_normals / norms
    
    # 映射到 RGB [0, 1]:  (-1, 1) -> (0, 1)
    face_colors = (smooth_face_normals + 1.0) / 2.0
    face_colors = np.clip(face_colors, 0, 1)
    
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'face_colors': face_colors # RGB颜色数组
    }

def generate_aligned_normal_map(projection_result, output_path, fixed_limits, dpi=600):
    """
    生成法线图 (使用 PolyCollection 绘制插值颜色)
    """
    points_2d = projection_result['points_2d']
    faces = projection_result['faces']
    face_colors = projection_result['face_colors']
    
    # 1. 创建固定尺寸画布 (10x10)
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    
    # 2. 填满 Axes
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('black') # 背景纯黑

    # 3. 准备顶点数据
    polys_verts = points_2d[faces]
    
    # 4. 绘制
    # edgecolors=face_colors 且 linewidths=0.5 用于消除三角形之间的黑色缝隙
    collection = PolyCollection(
        polys_verts, 
        facecolors=face_colors, 
        edgecolors=face_colors,
        linewidths=0.2, # 微小的线宽以填补缝隙
        antialiaseds=True,
        rasterized=True
    )
    ax.add_collection(collection)

    # 5. 应用统一边界 (关键)
    min_x, max_x, min_y, max_y = fixed_limits
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)

    ax.set_aspect('equal')
    ax.set_axis_off()

    # 6. 保存
    plt.savefig(output_path, dpi=dpi)
    plt.close()
    print(f"  -> 法线图已保存: {output_path}")

def main():
    print("===== 法线图生成工具 (透视+光滑渲染+对齐) =====")
    print("功能：生成与深度图/纹理图完全重叠的法线图 (Normal Map)")
    print("      蓝色=正对相机, 光滑插值风格")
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
        
        # 8. 投影范围
        print("\n投影范围选择:")
        print("1. 只投影牙列 (推荐)")
        print("2. 投影所有内容")
        project_only_teeth = False
        while True:
            try:
                choice = int(input("请输入选择 (默认1): ") or 1)
                if choice in [1, 2]:
                    project_only_teeth = (choice == 1)
                    break
            except ValueError: pass
        
        # 设置统一的投影参数 (与 Depth Map 脚本一致)
        focal_length = 800
        camera_distance = 200
        
        # 9. 执行投影计算 (计算几何 + 颜色)
        print("\n正在计算牙列模型法线数据...")
        tooth_res = project_mesh_for_smooth_normals(
            tooth_mesh, plane_params, keypoints, labels, project_only_teeth,
            focal_length=focal_length, camera_distance=camera_distance
        )
        
        print("\n正在计算无牙颌模型法线数据...")
        eden_res = project_mesh_for_smooth_normals(
            eden_mesh, plane_params, keypoints, None, False,
            focal_length=focal_length, camera_distance=camera_distance
        )
        
        # 10. 计算统一坐标边界 (Global Bounding Box)
        # 这一步保证了与之前生成的深度图完全重叠
        print("\n计算统一坐标边界...")
        
        def get_bounds(res):
            pts = res['points_2d'][res['faces']] 
            pts_flat = pts.reshape(-1, 2)
            if len(pts_flat) == 0: return 0, 0, 0, 0
            return pts_flat[:,0].min(), pts_flat[:,0].max(), pts_flat[:,1].min(), pts_flat[:,1].max()
            
        t_min_x, t_max_x, t_min_y, t_max_y = get_bounds(tooth_res)
        e_min_x, e_max_x, e_min_y, e_max_y = get_bounds(eden_res)
        
        global_min_x = min(t_min_x, e_min_x)
        global_max_x = max(t_max_x, e_max_x)
        global_min_y = min(t_min_y, e_min_y)
        global_max_y = max(t_max_y, e_max_y)
        
        # 强制正方形
        center_x = (global_min_x + global_max_x) / 2
        center_y = (global_min_y + global_max_y) / 2
        
        width = global_max_x - global_min_x
        height = global_max_y - global_min_y
        max_side = max(width, height)
        margin = max_side * 0.05 
        
        half_side = (max_side / 2) + margin
        
        fixed_limits = (
            center_x - half_side, center_x + half_side,
            center_y - half_side, center_y + half_side
        )
        
        print(f"全局边界: Center=({center_x:.1f}, {center_y:.1f}), Size={half_side*2:.1f}")
        
        # 11. 生成法线图
        print("\n正在绘制图像...")
        base_name = os.path.splitext(os.path.basename(tooth_file))[0].replace('_aligned', '')
        
        tooth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_tooth_normal.png")
        generate_aligned_normal_map(tooth_res, tooth_output, fixed_limits, dpi=600)
        
        eden_output = os.path.join(JAWPLANE_DIR, f"{base_name}_eden_normal.png")
        generate_aligned_normal_map(eden_res, eden_output, fixed_limits, dpi=600)
        
        print("\n===== 法线图生成完成 =====")
        print(f"1. {tooth_output}")
        print(f"2. {eden_output}")
        print("提示：图片已生成，请检查颜色是否平滑 (无明显三角面片)。")
        
    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()