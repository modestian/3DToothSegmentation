#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法线图生成工具 (正交投影版)
功能：
1. 加载牙列模型和无牙颌模型
2. 使用正交投影保持真实尺寸比例
3. 使用顶点法线插值实现光滑渲染
4. 确保输出图片坐标系一致、视野一致，可完美重叠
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

# 导入正交投影模块
from orthographic_projection import project_mesh_orthographic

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
    """加载OBJ模型 (确保法线存在)"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    print(f"成功加载OBJ模型: {os.path.basename(file_path)}")
    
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
    """计算平面方程"""
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal = normal / np.linalg.norm(normal)
    a, b, c = normal
    d = -np.dot(normal, p1)
    return a, b, c, d, normal

def generate_normal_map_ortho(projection_result, output_path, fixed_limits, dpi=600):
    """
    生成法线图 (正交投影版)
    使用顶点法线插值实现光滑渲染
    """
    points_2d = projection_result['points_2d']
    faces = projection_result['faces']
    vertex_normals = projection_result['vertex_normals']
    
    # 计算每个面的平滑法线（顶点法线平均值）
    n_v1 = vertex_normals[faces[:, 0]]
    n_v2 = vertex_normals[faces[:, 1]]
    n_v3 = vertex_normals[faces[:, 2]]
    
    smooth_face_normals = (n_v1 + n_v2 + n_v3) / 3.0
    
    # 归一化
    norms = np.linalg.norm(smooth_face_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    smooth_face_normals = smooth_face_normals / norms
    
    # 映射到 RGB [0, 1]: (-1, 1) -> (0, 1)
    face_colors = (smooth_face_normals + 1.0) / 2.0
    face_colors = np.clip(face_colors, 0, 1)
    
    # 1. 创建固定尺寸画布 (10x10)
    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    
    # 2. 填满 Axes
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('black')

    # 3. 准备顶点数据
    polys_verts = points_2d[faces]
    
    # 4. 使用 PolyCollection 绘制
    collection = PolyCollection(
        polys_verts, 
        facecolors=face_colors, 
        edgecolors=face_colors,
        linewidths=0.2,
        antialiaseds=True,
        rasterized=True
    )
    ax.add_collection(collection)

    # 5. 应用统一的坐标边界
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
    print("===== 法线图生成工具 (正交投影版) =====")
    print("功能：生成与正交投影图坐标系完全一致的法线图")
    print("      (RGB=法线方向, 光滑渲染)")
    print("      大小关系直接在图像中体现，无需透视畸变")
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
        
        # 8. 用户选择投影范围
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
        
        # 9. 执行正交投影计算
        print("\n正在计算牙列模型投影数据 (正交投影)...")
        tooth_res = project_mesh_orthographic(
            tooth_mesh, plane_params, keypoints, labels, project_only_teeth
        )
        
        print("\n正在计算无牙颌模型投影数据 (正交投影)...")
        eden_res = project_mesh_orthographic(
            eden_mesh, plane_params, keypoints, None, False
        )
        
        # 10. 计算统一坐标边界 (Global Bounding Box)
        print("\n计算统一坐标边界...")
        
        def get_bounds(res):
            pts = res['points_2d'][res['faces']] 
            pts_flat = pts.reshape(-1, 2)
            if len(pts_flat) == 0: return 0, 0, 0, 0
            return pts_flat[:,0].min(), pts_flat[:,0].max(), pts_flat[:,1].min(), pts_flat[:,1].max()
            
        t_min_x, t_max_x, t_min_y, t_max_y = get_bounds(tooth_res)
        e_min_x, e_max_x, e_min_y, e_max_y = get_bounds(eden_res)
        
        # 取并集
        global_min_x = min(t_min_x, e_min_x)
        global_max_x = max(t_max_x, e_max_x)
        global_min_y = min(t_min_y, e_min_y)
        global_max_y = max(t_max_y, e_max_y)
        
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
        
        # 11. 生成法线图
        print("\n正在绘制图像...")
        base_name = os.path.splitext(os.path.basename(tooth_file))[0].replace('_aligned', '')
        
        tooth_output = os.path.join(JAWPLANE_DIR, f"{base_name}_tooth_normal.png")
        generate_normal_map_ortho(tooth_res, tooth_output, fixed_limits, dpi=600)
        
        eden_output = os.path.join(JAWPLANE_DIR, f"{base_name}_eden_normal.png")
        generate_normal_map_ortho(eden_res, eden_output, fixed_limits, dpi=600)
        
        print("\n===== 法线图生成完成 =====")
        print(f"1. {tooth_output}")
        print(f"2. {eden_output}")
        print("提示：使用正交投影，大小关系直接在图像中体现，无需透视畸变。")
        
    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车退出...")

if __name__ == '__main__':
    main()
