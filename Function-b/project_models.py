#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型投影脚本 (修改版)
功能：
1. 加载旋转后的牙列模型和无牙颌模型
2. 使用透视投影 (Perspective Projection) - 算法与代码2一致
3. 输出两个模型的二维投影图像，且确保两张图坐标系一致可重叠
"""

import numpy as np
import trimesh
import os
import sys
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
# 以下函数已替换为 Code 2 的逻辑 (透视投影 + 相同的渲染风格)
# -------------------------------------------------------------------------

def project_mesh_perspective_texture(mesh, plane_params, keypoints, labels=None, project_only_teeth=False, 
                                     focal_length=800, camera_distance=200):
    """
    [From Code 2] 基于透视投影的纹理投影算法
    相机参数：距离 200mm, 焦距 800
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces.copy() # 复制避免修改原数据
    face_normals = mesh.face_normals.copy()
    
    # 根据选择过滤只包含牙列的面
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: 原始面数 {len(mesh.faces)} -> 牙列面数 {len(faces)}")
    
    # --- 1. 构建解剖学局部坐标系 ---
    origin = incisor # 原点
    z_axis_world = normal # 𬌗平面法线 (也是相机观察方向的反方向)
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    # 构建正交坐标系 (Right-Handed)
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)
    
    # --- 2. 设置相机 ---
    # 相机放置在平面上方 200mm 处
    camera_pos = origin + z_axis_world * camera_distance
    
    # --- 3. 坐标变换 (World -> Camera View Space) ---
    vec_cam_to_vertex = vertices - camera_pos
    
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world) # 深度
    
    # --- 4. 透视投影 (Perspective Divide) ---
    valid_depth_mask = z_cam > 1.0
    
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    # 透视公式: u = f * x / z
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    projected_points_2d = np.column_stack((u_coords, v_coords))
    
    # --- 5. 光照与剔除计算 ---
    face_dots = np.dot(face_normals, z_axis_world)
    
    # 背面剔除
    visible_mask = face_dots > -0.2
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask]
    
    # --- 6. 深度排序 (Painter's Algorithm) ---
    d0 = z_cam[visible_faces[:, 0]]
    d1 = z_cam[visible_faces[:, 1]]
    d2 = z_cam[visible_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    sort_indices = np.argsort(face_depths)[::-1]
    
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    return {
        'points_2d': projected_points_2d,
        'faces': sorted_faces,
        'face_dots': sorted_dots 
    }

def generate_texture_projection_perspective(projection_result, output_path, fixed_limits=None, dpi=600):
    """
    [修改版] 绘制排序后的面片
    关键修改：移除 tight_layout 和 bbox_inches='tight'，确保输出图像尺寸严格一致
    """
    points_2d = projection_result['points_2d']
    faces = projection_result['faces']
    face_dots = projection_result['face_dots']
    
    # 强制使用正方形画布 (10x10 inch)
    figsize = (10, 10)
    # 创建 Figure
    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor='white')
    
    # [关键修改] 手动创建填满整个画布的 Axes
    # 参数 [left, bottom, width, height] 全部为 0~1 的比例
    ax = fig.add_axes([0, 0, 1, 1])
    
    # 颜色映射
    colors = face_dots
    colors = np.clip(colors, 0, 1)
    
    # 准备顶点数据
    polys_verts = points_2d[faces]
    
    # 使用 PolyCollection
    collection = PolyCollection(
        polys_verts, 
        cmap='gray', 
        array=colors,
        edgecolors='face',
        linewidths=0.2,
        antialiaseds=True,
        rasterized=True
    )
    
    collection.set_clim(0.2, 1.0)
    ax.add_collection(collection)
    
    # 设置坐标轴范围
    if fixed_limits:
        min_x, max_x, min_y, max_y = fixed_limits
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
    else:
        # 自动缩放逻辑
        all_x = polys_verts[:, :, 0].flatten()
        all_y = polys_verts[:, :, 1].flatten()
        margin = max(all_x.max() - all_x.min(), all_y.max() - all_y.min()) * 0.05
        ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
        ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    
    # 保持纵横比一致
    ax.set_aspect('equal')
    # 关闭坐标轴显示
    ax.set_axis_off()
    
    # [关键修改] 保存时不使用 bbox_inches='tight'
    plt.savefig(output_path, dpi=dpi)
    plt.close()
    
    print(f"透视纹理投影图像已保存至: {output_path}")

def main():
    print("===== 模型投影工具 (透视版) =====")
    print("功能：根据牙列模型和标签找到三维平面，并对牙列模型和无牙颌模型进行投影")
    print("注意：输出风格已调整为与单模型投影工具一致 (透视投影, Dist=200, Focal=800)")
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
        
        # 6. 计算关键点 (基于牙列模型)
        print("\n正在计算关键点...")
        keypoints = find_tooth_keypoints(tooth_mesh, labels, tooth_file)
        p1, p2, p3 = keypoints
        
        # 7. 计算平面
        print("\n正在计算平面...")
        a, b, c, d, normal = calculate_plane_equation(p1, p2, p3)
        plane_params = (a, b, c, d, normal)
        print(f"𬌗平面法线: {normal}")
        
        # 8. 用户选择投影范围
        print("\n投影范围选择:")
        print("1. 只投影牙列")
        print("2. 投影所有内容")
        project_only_teeth = False
        while True:
            try:
                choice = int(input("请输入选择: "))
                if choice in [1, 2]:
                    project_only_teeth = (choice == 1)
                    break
            except ValueError: pass
        
        # 设置统一的投影参数 (与 Code 2 一致)
        focal_length = 800
        camera_distance = 200
        
        # 9. 执行透视投影计算
        print("\n正在执行牙列模型投影 (透视)...")
        tooth_projection_result = project_mesh_perspective_texture(
            tooth_mesh, plane_params, keypoints, labels, project_only_teeth,
            focal_length=focal_length, camera_distance=camera_distance
        )
        
        print("\n正在执行无牙颌模型投影 (透视)...")
        # 注意：这里传入的是 tooth_mesh 计算出的 keypoints 和 plane_params
        # 这确保了无牙颌模型使用与牙列模型完全相同的相机位置和角度
        eden_projection_result = project_mesh_perspective_texture(
            eden_mesh, plane_params, keypoints, None, False,
            focal_length=focal_length, camera_distance=camera_distance
        )
        
        # 10. 计算两张图的统一边界 (Global Bounding Box)
        # 这是为了确保两张图在叠加时能够对齐
        print("\n计算统一坐标边界...")
        
        def get_bounds(res):
            pts = res['points_2d'][res['faces']] 
            pts_flat = pts.reshape(-1, 2)
            if len(pts_flat) == 0: return 0, 0, 0, 0
            return pts_flat[:,0].min(), pts_flat[:,0].max(), pts_flat[:,1].min(), pts_flat[:,1].max()
            
        t_min_x, t_max_x, t_min_y, t_max_y = get_bounds(tooth_projection_result)
        e_min_x, e_max_x, e_min_y, e_max_y = get_bounds(eden_projection_result)
        
        # 1. 取两者的最大并集范围
        global_min_x = min(t_min_x, e_min_x)
        global_max_x = max(t_max_x, e_max_x)
        global_min_y = min(t_min_y, e_min_y)
        global_max_y = max(t_max_y, e_max_y)
        
        # 2. 计算中心点和长宽
        center_x = (global_min_x + global_max_x) / 2
        center_y = (global_min_y + global_max_y) / 2
        
        width = global_max_x - global_min_x
        height = global_max_y - global_min_y
        
        # 3. [关键] 强制将边界框变为正方形 (取长边)
        # 这样能保证映射到正方形图片时，缩放比例完全一致
        max_side = max(width, height)
        margin = max_side * 0.05 # 5% 边距
        
        half_side = (max_side / 2) + margin
        
        fixed_limits = (
            center_x - half_side, center_x + half_side, # min_x, max_x
            center_y - half_side, center_y + half_side  # min_y, max_y
        )
        
        print(f"全局边界 (正方形): Center=({center_x:.2f}, {center_y:.2f}), Size={half_side*2:.2f}")
        
        # 11. 生成图像
        print("\n正在生成投影图像...")
        base_name = os.path.splitext(os.path.basename(tooth_file))[0].replace('_aligned', '')
        
        # 牙列投影图像
        tooth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_tooth_projection.png")
        generate_texture_projection_perspective(tooth_projection_result, tooth_output, fixed_limits=fixed_limits, dpi=600)
        
        # 无牙颌投影图像
        eden_output = os.path.join(JAWPLANE_DIR, f"{base_name}_eden_projection.png")
        generate_texture_projection_perspective(eden_projection_result, eden_output, fixed_limits=fixed_limits, dpi=600)
        
        print("\n===== 投影完成 =====")
        print(f"牙列模型投影图像: {tooth_output}")
        print(f"无牙颌模型投影图像: {eden_output}")
        print("提示：由于使用了统一的坐标边界，这两张图片可以在 PPT/PS 中直接居中重叠，位置将完美对齐。")
        
    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()