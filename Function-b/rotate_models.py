#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型旋转脚本
功能：
1. 旋转牙列模型（与rotate_direction.py原理相同）
2. 保持无牙颌模型与牙列模型质心相同
3. 对无牙颌模型应用相同的旋转矩阵
"""

import os
import sys
import numpy as np
import trimesh
from sklearn.decomposition import PCA

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DIR = os.path.join(PROJECT_ROOT, 'ConvertedOBJ')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'AlignedMeshes')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def list_files_in_directory(directory=INPUT_DIR):
    """
    列出指定目录中所有OBJ模型文件
    """
    # 检查目录是否存在
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"目录不存在，已创建: {directory}")
        return []
    
    # 获取目录中所有OBJ文件
    obj_files = []
    for file in os.listdir(directory):
        if os.path.isfile(os.path.join(directory, file)):
            ext = os.path.splitext(file)[1].lower()
            if ext == '.obj':
                obj_files.append(file)
    
    return obj_files

def select_file(title="选择文件", directory=INPUT_DIR):
    """
    从指定目录列出的文件中选择
    """
    files = list_files_in_directory(directory)
    
    if not files:
        print(f"{directory}目录中没有找到OBJ模型文件")
        return None
    
    print(f"\n{title}：")
    print(f"{directory}目录下找到 {len(files)} 个OBJ文件：")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file}")
    
    # 让用户选择
    while True:
        try:
            choice = input(f"请输入选择的编号 (1-{len(files)}): ").strip()
            if not choice:
                print("未选择文件")
                return None
            
            index = int(choice) - 1
            if 0 <= index < len(files):
                selected_file = os.path.join(directory, files[index])
                print(f"选择了: {selected_file}")
                return selected_file
            else:
                print(f"无效的编号，请输入1-{len(files)}之间的数字")
        except ValueError:
            print("请输入有效的数字")
        except KeyboardInterrupt:
            print("\n操作取消")
            return None

def load_mesh(file_path):
    """
    加载模型并预处理
    """
    try:
        mesh = trimesh.load_mesh(file_path)
        if isinstance(mesh, trimesh.Scene):
            print("检测到Scene对象，正在合并为单网格...")
            mesh = mesh.dump(concatenate=True)
        
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"无法解析为Trimesh对象: {type(mesh)}")

        if mesh.vertex_normals is None or mesh.vertex_normals.shape != mesh.vertices.shape:
            mesh.compute_normals()
            
        return mesh
    except Exception as e:
        print(f"加载模型失败: {e}")
        raise

def compute_principal_axes(mesh):
    """
    使用PCA计算主轴
    返回排序后的特征向量 (axes) 和质心
    axes[:, 0] = 最小方差 (Z候选)
    axes[:, 1] = 中间方差 (Y候选)
    axes[:, 2] = 最大方差 (X候选)
    """
    vertices = mesh.vertices
    centroid = np.mean(vertices, axis=0)
    centered_vertices = vertices - centroid
    cov_matrix = np.cov(centered_vertices.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 排序：特征值从小到大
    idx = np.argsort(eigenvalues)
    axes = eigenvectors[:, idx]
    return axes, centroid

def align_mesh_pca(mesh):
    """
    核心对齐逻辑：
    1. Z轴朝上
    2. Y轴朝后 (与凸方向相反)
    返回旋转后的模型和旋转矩阵
    """
    # 1. 归一化位置：移至原点
    original_centroid = mesh.centroid
    mesh.vertices -= original_centroid
    
    # 2. 获取PCA主轴
    axes, _ = compute_principal_axes(mesh)
    raw_z = axes[:, 0]  # 厚度/上下
    raw_y = axes[:, 1]  # 深度/前后
    raw_x = axes[:, 2]  # 宽度/左右
    
    # --- 3. 轴方向消歧 ---
    
    # 3.1 确定 Z 轴 (指向牙尖/上方)
    # 逻辑：平均法线通常指向咬合面外部
    avg_normal = np.mean(mesh.vertex_normals, axis=0)
    if np.dot(avg_normal, raw_z) < 0:
        final_z = -raw_z
    else:
        final_z = raw_z
        
    # 3.2 确定 Y 轴 (指向牙弓开口/后方)
    # 对比 raw_y 两端的顶点在 raw_x 方向上的离散程度
    y_projections = np.dot(mesh.vertices, raw_y)
    min_threshold = np.percentile(y_projections, 5)
    max_threshold = np.percentile(y_projections, 95)
    indices_min = np.where(y_projections < min_threshold)[0] # 负端
    indices_max = np.where(y_projections > max_threshold)[0] # 正端
    x_projections = np.dot(mesh.vertices, raw_x)
    std_min = np.std(x_projections[indices_min]) if len(indices_min) > 0 else 0
    std_max = np.std(x_projections[indices_max]) if len(indices_max) > 0 else 0

    print(f"  端点检测 - 负端宽度离散度: {std_min:.2f}, 正端宽度离散度: {std_max:.2f}")

    if std_max > std_min:
        print("  判定：raw_y 正方向指向开口/后方")
        final_y = raw_y
    else:
        print("  判定：raw_y 正方向指向凸面/前方 (需翻转)")
        final_y = -raw_y

    # 3.3 构建正交基 (X = Y cross Z)
    z_axis = final_z / np.linalg.norm(final_z)
    y_axis = final_y / np.linalg.norm(final_y)
    
    # 正交化修正 (Gram-Schmidt): 确保 Y 垂直于 Z
    y_axis = y_axis - np.dot(y_axis, z_axis) * z_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    # 计算 X 轴 (右手定则: Y x Z = X)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    # 4. 构建旋转矩阵 [x, y, z] -> Identity
    # 变换矩阵 R 将局部基向量映射到世界坐标轴
    # Row 0: new X axis
    # Row 1: new Y axis
    # Row 2: new Z axis
    rotation_matrix = np.array([x_axis, y_axis, z_axis])
    
    # 5. 应用变换
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    mesh.apply_transform(transform)
    
    # 6. 恢复到原始质心位置
    mesh.vertices += original_centroid
    
    print("对齐结果总结:")
    print("  +Z: 上方 (牙尖)")
    print("  +Y: 后方 (咽喉/开口) -> [符合需求: 与凸方向相反]")
    print("  -Y: 前方 (牙弓凸面)")
    
    return mesh, rotation_matrix, original_centroid

def apply_same_rotation(mesh, rotation_matrix, reference_centroid):
    """
    对模型应用相同的旋转，并确保与参考模型具有相同的质心
    """
    # 1. 计算当前模型的质心
    current_centroid = mesh.centroid
    
    # 2. 将模型移动到原点
    mesh.vertices -= current_centroid
    
    # 3. 应用旋转矩阵
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    mesh.apply_transform(transform)
    
    # 4. 将模型移动到参考质心位置
    mesh.vertices += reference_centroid
    
    return mesh

def main():
    print("===== 模型旋转工具 =====")
    print("功能：旋转牙列模型并将相同旋转应用到无牙颌模型")
    print()
    
    # 选择牙列模型
    print("1. 选择牙列模型 (upper jaw tooth)")
    tooth_file = select_file(title="选择牙列模型 (upper jaw tooth)")
    if not tooth_file:
        print("未选择牙列模型，程序退出")
        return
    
    # 选择无牙颌模型
    print("\n2. 选择无牙颌模型 (upper jaw eden)")
    eden_file = select_file(title="选择无牙颌模型 (upper jaw eden)")
    if not eden_file:
        print("未选择无牙颌模型，程序退出")
        return
    
    print("\n正在加载模型...")
    
    # 加载模型
    tooth_mesh = load_mesh(tooth_file)
    eden_mesh = load_mesh(eden_file)
    
    print("\n正在旋转牙列模型...")
    
    # 旋转牙列模型
    rotated_tooth_mesh, rotation_matrix, tooth_centroid = align_mesh_pca(tooth_mesh)
    
    print("\n正在对无牙颌模型应用相同的旋转...")
    
    # 对无牙颌模型应用相同的旋转
    rotated_eden_mesh = apply_same_rotation(eden_mesh, rotation_matrix, tooth_centroid)
    
    print("\n正在保存旋转后的模型...")
    
    # 保存旋转后的模型
    tooth_output = os.path.join(OUTPUT_DIR, "upper_jaw_tooth_aligned.obj")
    eden_output = os.path.join(OUTPUT_DIR, "upper_jaw_eden_aligned.obj")
    
    rotated_tooth_mesh.export(tooth_output)
    rotated_eden_mesh.export(eden_output)
    
    print(f"牙列模型保存至: {tooth_output}")
    print(f"无牙颌模型保存至: {eden_output}")
    
    print("\n===== 旋转完成 =====")

if __name__ == "__main__":
    main()