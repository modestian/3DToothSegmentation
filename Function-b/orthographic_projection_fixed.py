#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
正交投影模块 - 保持真实尺寸比例
功能：
1. 使用正交投影替代透视投影
2. 保持模型的实际尺寸比例
3. 无透视畸变，大小关系直接在图像中体现
"""

import numpy as np

def project_mesh_orthographic(mesh, plane_params, keypoints, 
                              labels=None, project_only_teeth=False):
    """
    正交投影 - 保持真实尺寸比例
    
    Args:
        mesh: trimesh模型
        plane_params: 平面参数 (a, b, c, d, normal)
        keypoints: 关键点 (incisor, l_molar, r_molar)
        labels: 分割标签
        project_only_teeth: 是否只投影牙列
    
    Returns:
        dict: 包含投影结果的字典
    """
    _, _, _, _, normal = plane_params
    incisor, l_molar, r_molar = keypoints
    
    vertices = mesh.vertices
    faces = mesh.faces.copy()
    face_normals = mesh.face_normals.copy()
    vertex_normals = mesh.vertex_normals.copy()
    
    # 过滤非牙齿区域
    if project_only_teeth and labels is not None:
        tooth_vertices_mask = labels != 0
        faces_mask = np.any(tooth_vertices_mask[faces], axis=1)
        faces = faces[faces_mask]
        face_normals = face_normals[faces_mask]
        print(f"牙列过滤: 原始面数 {len(mesh.faces)} -> 牙列面数 {len(faces)}")
    
    # 构建坐标系
    origin = incisor
    z_axis_world = normal
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)
    
    # 正交投影：直接投影到XY平面
    x_proj = np.dot(vertices - origin, x_axis_world)
    y_proj = np.dot(vertices - origin, y_axis_world)
    # 保留Z坐标（高度/深度信息）
    z_proj = np.dot(vertices - origin, z_axis_world)
    
    projected_points_2d = np.column_stack((x_proj, y_proj))
    
    # 背面剔除
    face_dots = np.dot(face_normals, z_axis_world)
    visible_mask = face_dots > -0.2
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask]
    
    # 按Z坐标排序（从远到近，即从下到上）
    face_centers_z = np.mean(z_proj[visible_faces], axis=1)
    sort_indices = np.argsort(face_centers_z)
    
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    # 转换法线到相机空间
    nx = np.dot(vertex_normals, x_axis_world)
    ny = np.dot(vertex_normals, y_axis_world)
    nz = np.dot(vertex_normals, z_axis_world)
    rotated_vertex_normals = np.column_stack((nx, ny, nz))
    
    return {
        'points_2d': projected_points_2d,
        'points_3d': np.column_stack((x_proj, y_proj, z_proj)),  # 包含Z坐标
        'faces': sorted_faces,
        'face_dots': sorted_dots,
        'vertex_normals': rotated_vertex_normals,
        'z_values': z_proj  # Z坐标用于深度图
    }
