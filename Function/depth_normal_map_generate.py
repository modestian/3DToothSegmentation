#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
深度图与法线图整合生成工具（批量处理版）
功能：
1. 加载对齐后的牙列模型和分割结果
2. 基于解剖标志点计算投影平面
3. 使用透视投影生成深度图
4. 使用透视投影生成法线图
5. 支持单独生成或同时生成
6. 支持批量处理多个模型文件
7. 支持为每个模型选择任意JSON文件（包括多个）进行投影
8. 支持批量选择多个OBJ模型和对应JSON文件

整合自：depth_map_generate.py + normal_map_generate.py
"""

import numpy as np
import trimesh
import os
import json
import sys
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation
from PIL import Image

# 设置PIL允许的最大图像像素限制
Image.MAX_IMAGE_PIXELS = None

# 设置路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALIGNED_MESHES_DIR = os.path.join(BASE_DIR, 'AlignedMeshes')
RESULT_DIR = os.path.join(BASE_DIR, 'ResultJson')
JAWPLANE_DIR = os.path.join(BASE_DIR, 'JawPlaneOutput')

# 确保输出目录存在
os.makedirs(JAWPLANE_DIR, exist_ok=True)

# 牙齿标签映射
TOOTH_LABEL_MAP = {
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


# ============================================================================
# 公共工具函数
# ============================================================================

def load_mesh(file_path):
    """加载OBJ模型"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    mesh = trimesh.load(file_path, process=False, maintain_order=True)
    
    if mesh.vertex_normals is None or len(mesh.vertex_normals) == 0:
        mesh.compute_vertex_normals()
        
    if mesh.face_normals is None:
        mesh.compute_face_normals()
        
    return mesh


def load_segmentation_result(json_path):
    """加载分割结果"""
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON不存在: {json_path}")

    with open(json_path, 'r') as f:
        data = json.load(f)

    keys = ['labels', 'vertex_labels', 'segmentation']
    for k in keys:
        if k in data:
            return np.array(data[k]).reshape(-1)
            
    for v in data.values():
        if isinstance(v, dict):
            for k in keys:
                if k in v:
                    return np.array(v[k]).reshape(-1)
                    
    raise ValueError("无法解析JSON中的标签数据")


def determine_jaw_type(filename):
    """根据文件名确定颌骨类型"""
    fname = filename.lower()
    if 'lower' in fname or 'mandible' in fname:
        return 'lower'
    return 'upper'


def find_matching_json(base_name, json_folder):
    """查找匹配的JSON文件"""
    import re
    json_path = os.path.join(json_folder, base_name + '.json')
    if os.path.exists(json_path):
        return json_path
    base_clean = re.sub(r'[^a-zA-Z0-9]', '', base_name).lower()
    for f in os.listdir(json_folder):
        if f.endswith('.json'):
            f_clean = re.sub(r'[^a-zA-Z0-9]', '', os.path.splitext(f)[0]).lower()
            if base_clean in f_clean or f_clean in base_clean:
                return os.path.join(json_folder, f)
    return None


def get_anatomical_frame_and_keypoints(mesh, labels, filename):
    """
    计算基于解剖标志点的局部坐标系和关键点
    返回：旋转矩阵、原点、关键点
    """
    vertices = mesh.vertices
    jaw_type = determine_jaw_type(filename)
    target_labels = TOOTH_LABEL_MAP[jaw_type]
    
    idx_L1 = np.where(labels == target_labels['central_incisor_left'])[0]
    idx_R1 = np.where(labels == target_labels['central_incisor_right'])[0]
    idx_L6 = np.where(labels == target_labels['first_molar_left'])[0]
    idx_R6 = np.where(labels == target_labels['first_molar_right'])[0]

    if len(idx_L1) == 0 or len(idx_R1) == 0:
        raise ValueError("缺少中切牙标签，无法定位坐标系")
    if len(idx_L6) == 0 or len(idx_R6) == 0:
        raise ValueError("缺少第一磨牙标签，无法定位坐标系")

    v_L1 = vertices[idx_L1]
    v_R1 = vertices[idx_R1]
    p_L1_top = v_L1[np.argmax(v_L1[:, 1])]
    p_R1_top = v_R1[np.argmax(v_R1[:, 1])]
    p_incisor = (p_L1_top + p_R1_top) / 2 

    v_L6 = vertices[idx_L6]
    v_R6 = vertices[idx_R6]
    p_L6 = v_L6[np.argmax(v_L6[:, 1])]
    p_R6 = v_R6[np.argmax(v_R6[:, 1])]

    v1 = p_L6 - p_incisor
    v2 = p_R6 - p_incisor
    z_axis = np.cross(v1, v2)
    z_axis /= np.linalg.norm(z_axis)
    
    molar_mid = (p_L6 + p_R6) / 2
    y_axis_rough = molar_mid - p_incisor
    y_axis_rough /= np.linalg.norm(y_axis_rough)
    
    x_axis = np.cross(y_axis_rough, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    
    origin = p_incisor
    rotation_matrix = np.vstack([x_axis, y_axis, z_axis])
    
    keypoints = {
        'incisor': p_incisor,
        'l_molar': p_L6,
        'r_molar': p_R6
    }
    
    return rotation_matrix, origin, keypoints


# ============================================================================
# 投影计算函数
# ============================================================================

def compute_perspective_projection(mesh, rotation_matrix, origin, labels=None, 
                                   project_only_teeth=True, focal_length=800, camera_distance=200):
    """
    计算透视投影
    返回投影结果，包含深度图和法线图所需的所有数据
    """
    vertices = mesh.vertices
    faces = mesh.faces
    face_normals = mesh.face_normals
    vertex_normals = mesh.vertex_normals
    
    valid_faces = faces
    valid_face_normals = face_normals
    
    if project_only_teeth and labels is not None:
        valid_vertex_mask = labels != 0
        face_mask = np.all(valid_vertex_mask[faces], axis=1)
        valid_faces = faces[face_mask]
        valid_face_normals = face_normals[face_mask]
    
    if len(valid_faces) == 0:
        raise ValueError("没有找到有效的面片")

    x_axis_world = rotation_matrix[0]
    y_axis_world = rotation_matrix[1]
    z_axis_world = rotation_matrix[2]

    camera_pos = origin + z_axis_world * camera_distance

    vec_cam_to_vertex = vertices - camera_pos

    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world)

    valid_depth_mask = z_cam > 1.0 
    
    u_coords = np.zeros_like(x_cam)
    v_coords = np.zeros_like(y_cam)
    
    u_coords[valid_depth_mask] = focal_length * (x_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    v_coords[valid_depth_mask] = focal_length * (y_cam[valid_depth_mask] / z_cam[valid_depth_mask])
    
    vertices_projected_2d = np.column_stack((u_coords, v_coords))

    vertex_normals_cam = vertex_normals @ rotation_matrix.T
    face_normals_cam = valid_face_normals @ rotation_matrix.T

    visible_mask = face_normals_cam[:, 2] > -0.2
    render_faces = valid_faces[visible_mask]
    render_face_normals_cam = face_normals_cam[visible_mask]

    d0 = z_cam[render_faces[:, 0]]
    d1 = z_cam[render_faces[:, 1]]
    d2 = z_cam[render_faces[:, 2]]
    face_depths = (d0 + d1 + d2) / 3.0
    
    sort_idx = np.argsort(face_depths)[::-1]
    sorted_faces = render_faces[sort_idx]
    sorted_face_normals_cam = render_face_normals_cam[sort_idx]

    return {
        'vertices_projected_2d': vertices_projected_2d,
        'sorted_faces': sorted_faces,
        'vertex_depths': z_cam,
        'vertex_normals_cam': vertex_normals_cam,
        'sorted_face_normals_cam': sorted_face_normals_cam
    }


# ============================================================================
# 深度图生成
# ============================================================================

def generate_depth_map(projection_result, output_path, dpi=600):
    """生成深度图"""
    points_2d = projection_result['vertices_projected_2d']
    vertex_depths = projection_result['vertex_depths']
    faces = projection_result['sorted_faces']

    x = points_2d[:, 0]
    y = points_2d[:, 1]
    z = vertex_depths

    active_indices = np.unique(faces)
    active_z = z[active_indices]
    
    z_min = np.percentile(active_z, 1)
    z_max = np.percentile(active_z, 99)

    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    ax.set_facecolor('black')

    triang = Triangulation(x, y, triangles=faces)

    collection = ax.tripcolor(triang, z, shading='gouraud', cmap='gray_r', 
                             vmin=z_min, vmax=z_max, rasterized=True)

    active_x = x[active_indices]
    active_y = y[active_indices]
    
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


# ============================================================================
# 法线图生成
# ============================================================================

def generate_normal_map(projection_result, output_path, dpi=600):
    """生成法线图"""
    vertices_projected_2d = projection_result['vertices_projected_2d']
    sorted_faces = projection_result['sorted_faces']
    vertex_normals_cam = projection_result['vertex_normals_cam']

    n_v1 = vertex_normals_cam[sorted_faces[:, 0]]
    n_v2 = vertex_normals_cam[sorted_faces[:, 1]]
    n_v3 = vertex_normals_cam[sorted_faces[:, 2]]
    
    smooth_face_normals = (n_v1 + n_v2 + n_v3) / 3.0
    
    norms = np.linalg.norm(smooth_face_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    smooth_face_normals /= norms
    
    face_colors = (smooth_face_normals + 1.0) / 2.0
    face_colors = np.clip(face_colors, 0, 1)

    fig = plt.figure(figsize=(10, 10), dpi=dpi, facecolor='black')
    ax = plt.gca()
    
    polys_verts = vertices_projected_2d[sorted_faces]
    
    collection = PolyCollection(
        polys_verts, 
        facecolors=face_colors, 
        edgecolors=face_colors, 
        linewidths=0.5, 
        antialiaseds=True, 
        rasterized=True
    )
    ax.add_collection(collection)
    
    all_x = polys_verts[:, :, 0].flatten()
    all_y = polys_verts[:, :, 1].flatten()
    
    x_range = all_x.max() - all_x.min()
    y_range = all_y.max() - all_y.min()
    margin = max(x_range, y_range) * 0.05
    
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
    
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout(pad=0)
    plt.savefig(output_path, facecolor='black', bbox_inches='tight', pad_inches=0, dpi=dpi)
    plt.close()


# ============================================================================
# 单个模型处理函数
# ============================================================================

def process_single_model(obj_file, json_path, generate_depth=True, generate_normal=True, 
                         focal_length=800, camera_distance=200, dpi=600, json_suffix=False):
    """
    处理单个模型文件
    参数:
        obj_file: OBJ文件名
        json_path: JSON文件的完整路径
        json_suffix: 是否在输出文件名中添加JSON名称后缀
    返回：处理结果字典
    """
    result = {
        'file': obj_file,
        'success': False,
        'depth_output': None,
        'normal_output': None,
        'error': None
    }
    
    try:
        base_name = os.path.splitext(obj_file)[0]
        json_name = os.path.splitext(os.path.basename(json_path))[0]
        mesh_path = os.path.join(ALIGNED_MESHES_DIR, obj_file)

        mesh = load_mesh(mesh_path)
        labels = load_segmentation_result(json_path)

        if len(mesh.vertices) != len(labels):
            min_len = min(len(mesh.vertices), len(labels))
            labels = labels[:min_len]

        rotation_matrix, origin, keypoints = get_anatomical_frame_and_keypoints(mesh, labels, obj_file)
        
        projection_result = compute_perspective_projection(
            mesh, rotation_matrix, origin, labels,
            project_only_teeth=True,
            focal_length=focal_length,
            camera_distance=camera_distance
        )

        # 构建输出文件名
        if json_suffix:
            output_base = f"{base_name}_{json_name}"
        else:
            output_base = base_name

        if generate_depth:
            depth_output = os.path.join(JAWPLANE_DIR, f"{output_base}_depth.png")
            generate_depth_map(projection_result, depth_output, dpi=dpi)
            result['depth_output'] = depth_output
        
        if generate_normal:
            normal_output = os.path.join(JAWPLANE_DIR, f"{output_base}_normal.png")
            generate_normal_map(projection_result, normal_output, dpi=dpi)
            result['normal_output'] = normal_output
        
        result['success'] = True
        
    except Exception as e:
        result['error'] = str(e)
    
    return result


# ============================================================================
# 批量选择函数
# ============================================================================

def select_multiple_items(items, item_type, max_selection=None):
    """
    批量选择项目
    参数:
        items: 项目列表
        item_type: 项目类型（用于提示）
        max_selection: 最大选择数量
    返回：选中的项目列表
    """
    print(f"\n{'='*50}")
    print(f"选择 {item_type}")
    print(f"{'='*50}")
    print(f"\n可用 {item_type} 列表 (共 {len(items)} 个):")
    print("-" * 50)
    
    for i, item in enumerate(items, 1):
        print(f"  {i:2d}. {item}")
    
    print("\n" + "-" * 50)
    print(f"提示: 输入编号用逗号分隔 (如: 1,3,5)")
    print(f"      输入 'all' 选择所有{item_type}")
    print(f"      输入 's' 跳过")
    print("-" * 50)
    
    while True:
        try:
            user_input = input(f"\n请选择{item_type}编号: ").strip()
            
            if user_input.lower() in ['s', 'skip']:
                print(f"  [跳过选择{item_type}]")
                return []
            
            if user_input.lower() == 'all':
                if max_selection and len(items) > max_selection:
                    print(f"  最多只能选择 {max_selection} 个{item_type}")
                    selected = items[:max_selection]
                else:
                    selected = items[:]
                print(f"  已选择 {len(selected)} 个{item_type}")
                return selected
            
            # 解析选择
            selected_indices = []
            parts = user_input.split(',')
            
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                try:
                    idx = int(part)
                    if 1 <= idx <= len(items):
                        selected_indices.append(idx - 1)  # 转换为0-based索引
                    else:
                        print(f"  警告: 编号 {idx} 超出范围 (1-{len(items)})")
                except ValueError:
                    print(f"  警告: '{part}' 不是有效的编号")
            
            # 去重并保持顺序
            seen = set()
            unique_indices = []
            for idx in selected_indices:
                if idx not in seen:
                    seen.add(idx)
                    unique_indices.append(idx)
            
            if not unique_indices:
                print(f"  未选择有效的{item_type}，请重新选择")
                continue
            
            # 限制最大选择数量
            if max_selection and len(unique_indices) > max_selection:
                print(f"  最多只能选择 {max_selection} 个{item_type}")
                unique_indices = unique_indices[:max_selection]
            
            selected = [items[idx] for idx in unique_indices]
            print(f"\n  已选择 {len(selected)} 个{item_type}:")
            for item in selected:
                print(f"    - {item}")
            
            return selected
            
        except KeyboardInterrupt:
            print("\n  用户中断")
            return []
        except Exception as e:
            print(f"  错误: {e}")
            print("  请重新选择")


def select_json_for_model(obj_file, all_json_files):
    """
    为指定模型手动选择JSON文件
    支持选择多个JSON文件，用逗号分隔
    可以选择任意可用的JSON文件进行投影
    返回：选中的JSON文件路径列表，如果跳过则返回空列表
    """
    print(f"\n{'='*50}")
    print(f"为模型 '{obj_file}' 选择JSON文件")
    print(f"{'='*50}")
    print(f"\n可用JSON文件列表 (共 {len(all_json_files)} 个):")
    print("-" * 50)
    
    for i, json_file in enumerate(all_json_files, 1):
        print(f"  {i:2d}. {json_file}")
    
    print("\n" + "-" * 50)
    print("提示: 可以选择任意JSON文件进行投影")
    print("      多个编号用逗号分隔 (如: 1,3,5)")
    print("      输入 's' 或回车跳过此模型")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\n请选择JSON编号: ").strip()
            
            # 跳过处理
            if not user_input or user_input.lower() in ['s', 'skip']:
                print("  [跳过此模型]")
                return []
            
            # 解析选择
            selected_indices = []
            parts = user_input.split(',')
            
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                try:
                    idx = int(part)
                    if 1 <= idx <= len(all_json_files):
                        selected_indices.append(idx - 1)  # 转换为0-based索引
                    else:
                        print(f"  警告: 编号 {idx} 超出范围 (1-{len(all_json_files)})")
                except ValueError:
                    print(f"  警告: '{part}' 不是有效的编号")
            
            # 去重并保持顺序
            seen = set()
            unique_indices = []
            for idx in selected_indices:
                if idx not in seen:
                    seen.add(idx)
                    unique_indices.append(idx)
            
            if not unique_indices:
                print("  未选择有效的JSON文件，请重新选择")
                continue
            
            # 构建路径列表
            selected_paths = []
            print(f"\n  已选择 {len(unique_indices)} 个JSON文件:")
            for idx in unique_indices:
                json_name = all_json_files[idx]
                json_path = os.path.join(RESULT_DIR, json_name)
                selected_paths.append(json_path)
                print(f"    - {json_name}")
            
            return selected_paths
            
        except KeyboardInterrupt:
            print("\n  用户中断")
            return []
        except Exception as e:
            print(f"  错误: {e}")
            print("  请重新选择")


# ============================================================================
# 主函数
# ============================================================================

def main():
    print("=" * 60)
    print("深度图与法线图整合生成工具（批量处理版）")
    print("=" * 60)
    
    try:
        # 检查目录
        if not os.path.exists(ALIGNED_MESHES_DIR):
            raise FileNotFoundError(f"AlignedMeshes 目录不存在: {ALIGNED_MESHES_DIR}")
        if not os.path.exists(RESULT_DIR):
            raise FileNotFoundError(f"ResultJson 目录不存在: {RESULT_DIR}")
            
        # 获取OBJ文件列表
        obj_files = [f for f in os.listdir(ALIGNED_MESHES_DIR) if f.lower().endswith('.obj')]
        if not obj_files:
            raise FileNotFoundError("未找到 OBJ 文件")

        # 获取JSON文件列表
        json_files = [f for f in os.listdir(RESULT_DIR) if f.endswith('.json')]
        if not json_files:
            raise FileNotFoundError("ResultJson 目录中没有JSON文件")

        print(f"\n找到 {len(obj_files)} 个OBJ模型文件")
        print(f"找到 {len(json_files)} 个JSON分割文件")

        # 选择处理模式
        print("\n" + "-" * 40)
        print("处理模式:")
        print("  1. 逐个模型单独处理（传统模式）")
        print("  2. 批量选择模型和对应JSON（快速模式）")
        print("-" * 40)
        
        while True:
            try:
                mode_choice = int(input("请选择处理模式 (默认1): ") or 1)
                if mode_choice in [1, 2]:
                    break
            except ValueError:
                pass
        
        if mode_choice == 1:
            # 传统模式：逐个处理
            print("\n可用模型:")
            for i, f in enumerate(obj_files, 1):
                print(f"  {i:2d}. {f}")
            
            # 选择要处理的模型
            selected_files = []
            print("\n请输入要处理的模型编号，用逗号分隔（如: 1,3,5）")
            print("或输入 'all' 选择所有模型")
            while True:
                try:
                    choice = input("选择模型: ").strip()
                    if choice.lower() == 'all':
                        selected_files = obj_files[:]
                        break
                    indices = [int(x.strip()) - 1 for x in choice.split(',')]
                    if all(0 <= idx < len(obj_files) for idx in indices):
                        selected_files = [obj_files[idx] for idx in indices]
                        break
                except ValueError:
                    pass
        else:
            # 快速模式：批量选择
            print("\n快速模式：批量选择模型和对应JSON文件")
            print("提示: 选择的模型数量和JSON数量应该相同，系统会按顺序一一对应")
            
            # 选择多个模型
            selected_files = select_multiple_items(obj_files, "模型")
            if not selected_files:
                print("\n未选择任何模型")
                input("\n按回车退出")
                return
            
            # 选择多个JSON文件
            selected_json_files = select_multiple_items(json_files, "JSON文件", len(selected_files))
            if not selected_json_files:
                print("\n未选择任何JSON文件")
                input("\n按回车退出")
                return
            
            # 显示匹配结果
            print("\n" + "=" * 60)
            print("模型与JSON匹配结果")
            print("=" * 60)
            
            match_pairs = []
            min_count = min(len(selected_files), len(selected_json_files))
            
            for i in range(min_count):
                obj_file = selected_files[i]
                json_file = selected_json_files[i]
                json_path = os.path.join(RESULT_DIR, json_file)
                match_pairs.append((obj_file, [json_path]))
                print(f"\n{obj_file} ↔ {json_file}")
            
            if len(selected_files) > len(selected_json_files):
                print(f"\n警告: 模型数量({len(selected_files)})大于JSON数量({len(selected_json_files)})")
                print("多余的模型将使用自动匹配或手动选择")
            elif len(selected_json_files) > len(selected_files):
                print(f"\n警告: JSON数量({len(selected_json_files)})大于模型数量({len(selected_files)})")
                print("多余的JSON将被忽略")

        # 选择生成选项
        print("\n" + "-" * 40)
        print("生成选项:")
        print("  1. 只生成深度图")
        print("  2. 只生成法线图")
        print("  3. 同时生成深度图和法线图")
        print("-" * 40)
        
        while True:
            try:
                gen_choice = int(input("请选择 (默认3): ") or 3)
                if gen_choice in [1, 2, 3]:
                    break
            except ValueError:
                pass
        
        generate_depth = gen_choice in [1, 3]
        generate_normal = gen_choice in [2, 3]

        # 配置参数
        CAM_DIST = 200
        FOCAL_LENGTH = 800
        DPI = 600
        
        print(f"\n配置参数: 相机距离={CAM_DIST}mm, 焦距={FOCAL_LENGTH}, DPI={DPI}")
        
        # 为每个模型匹配或选择JSON文件
        print("\n" + "=" * 60)
        print("匹配模型与JSON文件...")
        print("=" * 60)
        
        model_json_pairs = []  # 存储 (obj_file, [json_paths]) 元组
        
        if mode_choice == 2 and 'match_pairs' in locals() and len(match_pairs) > 0:
            # 快速模式：使用预设的匹配对
            model_json_pairs = match_pairs
            # 验证文件是否存在
            valid_pairs = []
            for obj_file, json_paths in model_json_pairs:
                mesh_path = os.path.join(ALIGNED_MESHES_DIR, obj_file)
                if os.path.exists(mesh_path):
                    valid_paths = []
                    for json_path in json_paths:
                        if os.path.exists(json_path):
                            valid_paths.append(json_path)
                        else:
                            print(f"  警告: JSON文件不存在 - {json_path}")
                    if valid_paths:
                        valid_pairs.append((obj_file, valid_paths))
                    else:
                        print(f"  跳过: {obj_file} (无可用JSON)")
                else:
                    print(f"  警告: OBJ文件不存在 - {mesh_path}")
            model_json_pairs = valid_pairs
        else:
            # 传统模式：逐个处理
            for obj_file in selected_files:
                base_name = os.path.splitext(obj_file)[0]
                json_path = find_matching_json(base_name, RESULT_DIR)
                
                if json_path:
                    # 自动匹配成功
                    print(f"\n✓ {obj_file}")
                    print(f"  自动匹配: {os.path.basename(json_path)}")
                    model_json_pairs.append((obj_file, [json_path]))
                else:
                    # 自动匹配失败，手动选择
                    print(f"\n✗ {obj_file}")
                    print(f"  未找到匹配的JSON文件")
                    print(f"  请选择任意JSON文件进行投影")
                    
                    json_paths = select_json_for_model(obj_file, json_files)
                    
                    if json_paths and len(json_paths) > 0:
                        model_json_pairs.append((obj_file, json_paths))
                    else:
                        print(f"  [已跳过此模型]")
        
        if not model_json_pairs:
            print("\n没有需要处理的模型")
            input("\n按回车退出")
            return
        
        # 计算总任务数
        total_tasks = sum(len(json_paths) for _, json_paths in model_json_pairs)
        
        print("\n" + "=" * 60)
        print(f"开始处理 {len(model_json_pairs)} 个模型，共 {total_tasks} 个投影任务")
        print("=" * 60)
        
        # 处理所有任务
        results = []
        success_count = 0
        fail_count = 0
        task_num = 0
        
        for obj_file, json_paths in model_json_pairs:
            for json_path in json_paths:
                task_num += 1
                json_name = os.path.splitext(os.path.basename(json_path))[0]
                
                print(f"\n[{task_num}/{total_tasks}] 处理: {obj_file}")
                print(f"  JSON: {json_name}")
                print("-" * 40)
                
                # 如果有多个JSON，添加后缀区分
                use_json_suffix = len(json_paths) > 1
                
                result = process_single_model(
                    obj_file, 
                    json_path,
                    generate_depth=generate_depth,
                    generate_normal=generate_normal,
                    focal_length=FOCAL_LENGTH,
                    camera_distance=CAM_DIST,
                    dpi=DPI,
                    json_suffix=use_json_suffix
                )
                
                results.append(result)
                
                if result['success']:
                    success_count += 1
                    print(f"  ✓ 成功")
                    if result['depth_output']:
                        print(f"    深度图: {os.path.basename(result['depth_output'])}")
                    if result['normal_output']:
                        print(f"    法线图: {os.path.basename(result['normal_output'])}")
                else:
                    fail_count += 1
                    print(f"  ✗ 失败: {result['error']}")

        # 输出汇总
        print("\n" + "=" * 60)
        print("批量处理完成!")
        print("=" * 60)
        print(f"\n处理结果汇总:")
        print(f"  成功: {success_count} 个")
        print(f"  失败: {fail_count} 个")
        
        if fail_count > 0:
            print("\n失败列表:")
            for result in results:
                if not result['success']:
                    print(f"  - {result['file']}: {result['error']}")
        
        print(f"\n输出目录: {JAWPLANE_DIR}")
        
        input("\n按回车退出")

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        input("\n按回车退出")


if __name__ == "__main__":
    main()
