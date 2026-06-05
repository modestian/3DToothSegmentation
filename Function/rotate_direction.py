#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
三维义齿模型方向旋转工具 (修正版 - Y轴指向牙弓开口/后方)

功能：基于PCA自动分析牙列主轴，并将模型旋转至标准右手坐标系
- 旋转中心：模型质心，输出保留旋转前的质心位置
- Z轴 (正): 垂直向上 (牙尖/咬合面方向)
- Y轴 (正): 指向牙弓开口/咽喉方向 (即：与牙弓凸方向相反)
- Y轴 (负): 指向牙弓凸方向 (前牙)
- X轴: 左右方向
"""

import os
import sys
import numpy as np
import trimesh
import argparse
import time

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

INPUT_DIR = os.path.join(PROJECT_ROOT, 'ConvertedOBJ')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'AlignedMeshes')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_mesh(file_path):
    """加载模型并预处理"""
    try:
        # 分割结果按顶点顺序写出，因此旋转阶段不能合并或重排顶点。
        mesh = trimesh.load_mesh(file_path, process=False, maintain_order=True)
        if isinstance(mesh, trimesh.Scene):
            print("检测到 Scene 对象，正在合并为单网格...")
            mesh = mesh.dump(concatenate=True)
        
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"无法解析为 Trimesh 对象: {type(mesh)}")

        if mesh.vertex_normals is None or mesh.vertex_normals.shape != mesh.vertices.shape:
            mesh.compute_normals()
            
        return mesh
    except Exception as e:
        print(f"加载模型失败: {e}")
        raise


def compute_principal_axes(mesh):
    """
    使用 PCA 计算主轴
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
    """
    # 1. 归一化位置：移至原点。旋转后恢复原质心，与 Function-b 保持一致。
    original_centroid = mesh.centroid.copy()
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
    # 需求：Y轴与牙弓凸方向相反。这意味着 Y轴正方向应指向开口端（后牙）。
    
    # 算法：对比 raw_y 两端的顶点在 raw_x 方向上的离散程度（方差）。
    # U型牙弓特征：
    # - 闭合端（前牙/凸面）：左右跨度较小，是一个连续的弧。
    # - 开口端（后牙/凹面）：左右跨度较大，且分为左右两支。
    
    # 将顶点投影到 raw_y 轴上
    y_projections = np.dot(mesh.vertices, raw_y)
    
    # 取两端的切片 (例如前5%和后5%)
    min_threshold = np.percentile(y_projections, 5)
    max_threshold = np.percentile(y_projections, 95)
    
    # 获取两端的顶点索引
    indices_min = np.where(y_projections < min_threshold)[0] # 负端
    indices_max = np.where(y_projections > max_threshold)[0] # 正端
    
    # 计算这两组点在 raw_x 轴上的标准差(宽度的离散度)
    x_projections = np.dot(mesh.vertices, raw_x)
    
    std_min = np.std(x_projections[indices_min]) if len(indices_min) > 0 else 0
    std_max = np.std(x_projections[indices_max]) if len(indices_max) > 0 else 0
    
    print(f"  端点检测 - 负端宽度离散度: {std_min:.2f}, 正端宽度离散度: {std_max:.2f}")

    if std_max > std_min:
        # 正端更宽 -> 正端是开口(后方) -> 负端是凸面(前方)
        # raw_y 的方向即为指向后方
        print("  判定：raw_y 正方向指向开口/后方")
        final_y = raw_y
    else:
        # 负端更宽 -> 负端是开口(后方) -> 正端是凸面(前方)
        # raw_y 指向前方，需要翻转，使其指向后方
        print("  判定：raw_y 正方向指向凸面/前方 (需翻转)")
        final_y = -raw_y

    # 3.3 构建正交基 (X = Y cross Z)
    # 此时：
    # final_z 指上
    # final_y 指后 (与凸方向相反)
    
    z_axis = final_z / np.linalg.norm(final_z)
    y_axis = final_y / np.linalg.norm(final_y)
    
    # 正交化修正 (Gram-Schmidt): 确保 Y 垂直于 Z
    y_axis = y_axis - np.dot(y_axis, z_axis) * z_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    # 计算 X 轴 (右手定则: Y x Z = X ??? 不，通常是 X x Y = Z => X = Y x Z)
    # 这里的目标是标准右手系：拇指X，食指Y，中指Z。
    # X = Y x Z 是错误的。
    # 正确的右手系关系：X cross Y = Z.
    # 所以 X = Y cross Z 吗？
    #   i x j = k (X x Y = Z)
    #   j x k = i (Y x Z = X) -> 正确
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

    # 6. 恢复到旋转前的质心位置
    mesh.vertices += original_centroid
    
    print("对齐结果总结:")
    print("  +Z: 上方 (牙尖)")
    print("  +Y: 后方 (咽喉/开口) -> [符合需求: 与凸方向相反]")
    print("  -Y: 前方 (牙弓凸面)")
    
    return mesh


def process_file(input_file, force=False):
    input_path = os.path.join(INPUT_DIR, input_file)
    if not os.path.exists(input_path):
        print(f"错误：文件不存在 - {input_path}")
        return False

    base_name = os.path.splitext(input_file)[0]
    output_file = f"{base_name}_aligned.obj"
    output_path = os.path.join(OUTPUT_DIR, output_file)

    newest_dependency = max(os.path.getmtime(input_path), os.path.getmtime(__file__))
    if not force and os.path.exists(output_path) and os.path.getmtime(output_path) >= newest_dependency:
        print(f"跳过未变化模型: {input_file} -> {output_file}")
        return True

    print(f"\n正在处理: {input_file}")
    start_time = time.time()
    try:
        mesh = load_mesh(input_path)
        mesh = align_mesh_pca(mesh)

        mesh.export(output_path)
        print(f"已保存至: {output_path} ({time.time() - start_time:.1f}s)")
        return True
    except Exception as e:
        print(f"处理出错: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description='三维义齿模型方向旋转工具 (从ConvertedOBJ读取)')
    parser.add_argument('--input', nargs='+', help='一个或多个输入模型文件名')
    parser.add_argument('--all', action='store_true', help='处理所有OBJ文件')
    parser.add_argument('--force', action='store_true', help='强制重新生成已存在的对齐模型')
    args = parser.parse_args()

    succeeded = True
    if args.input:
        for input_file in args.input:
            succeeded = process_file(input_file, force=args.force) and succeeded
    elif args.all:
        if not os.path.isdir(INPUT_DIR):
            print(f"输入目录不存在: {INPUT_DIR}")
            sys.exit(1)
        files = sorted(
            f for f in os.listdir(INPUT_DIR)
            if 'tooth' in f.lower() and f.lower().endswith('.obj')
        )
        if not files:
            print(f"{INPUT_DIR} 目录下没有文件名包含 tooth 的OBJ文件")
            return
        for f in files:
            succeeded = process_file(f, force=args.force) and succeeded
    else:
        parser.print_help()

    if not succeeded:
        sys.exit(1)

if __name__ == "__main__":
    main()
