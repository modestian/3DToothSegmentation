#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
正交投影模块 - 保持真实尺寸比例
功能：
1. 使用正交投影替代透视投影（与透视投影相同视角）
2. 保持模型的实际尺寸比例
3. 无透视畸变，大小关系直接在图像中体现
"""

import numpy as np

def project_mesh_orthographic(mesh, plane_params, keypoints, 
                              labels=None, project_only_teeth=False,
                              focal_length=800, camera_distance=200):
    """
    正交投影 - 与透视投影使用相同的相机坐标系，但无透视畸变
    
    Args:
        mesh: trimesh模型
        plane_params: 平面参数 (a, b, c, d, normal)
        keypoints: 关键点 (incisor, l_molar, r_molar)
        labels: 分割标签
        project_only_teeth: 是否只投影牙列
        focal_length: 焦距（用于保持与透视投影相同的坐标范围）
        camera_distance: 相机距离（用于保持与透视投影相同的坐标范围）
    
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
    
    # 构建坐标系（与透视投影完全一致）
    origin = incisor
    z_axis_world = normal  # 法线方向（垂直向上）
    
    molar_midpoint = (l_molar + r_molar) / 2
    y_axis_rough = molar_midpoint - incisor  # 从前牙指向磨牙
    y_axis_rough = y_axis_rough / np.linalg.norm(y_axis_rough)
    
    x_axis_world = np.cross(y_axis_rough, z_axis_world)
    x_axis_world = x_axis_world / np.linalg.norm(x_axis_world)
    
    y_axis_world = np.cross(z_axis_world, x_axis_world)
    y_axis_world = y_axis_world / np.linalg.norm(y_axis_world)
    
    # 正交投影：使用与透视投影相同的相机坐标系
    # 相机位置
    camera_pos = origin + z_axis_world * camera_distance
    
    # 计算顶点相对于相机的向量（与透视投影一致）
    vec_cam_to_vertex = vertices - camera_pos
    
    # X坐标：左右方向
    x_cam = np.dot(vec_cam_to_vertex, x_axis_world)
    # Y坐标：前后方向
    y_cam = np.dot(vec_cam_to_vertex, y_axis_world)
    # Z坐标：深度（距离相机的距离，用于深度图）
    z_cam = np.dot(vec_cam_to_vertex, -z_axis_world)
    
    # 正交投影：使用与透视投影相同的坐标范围
    # 通过 focal_length / camera_distance 来归一化坐标
    scale = focal_length / camera_distance
    x_proj = x_cam * scale   # X轴保持原方向，与模型一致
    y_proj = y_cam * scale   # Y轴保持原方向，与模型一致
    
    projected_points_2d = np.column_stack((x_proj, y_proj))
    
    # 背面剔除（剔除背向Z轴的面）
    face_dots = np.dot(face_normals, z_axis_world)
    visible_mask = face_dots > -0.2
    
    visible_faces = faces[visible_mask]
    visible_face_dots = face_dots[visible_mask]
    
    # 按Z坐标排序（从远到近，painter's algorithm）
    face_centers_z = np.mean(z_cam[visible_faces], axis=1)
    sort_indices = np.argsort(face_centers_z)[::-1]  # 从远到近
    
    sorted_faces = visible_faces[sort_indices]
    sorted_dots = visible_face_dots[sort_indices]
    
    # 转换法线到相机空间
    nx = np.dot(vertex_normals, x_axis_world)
    ny = np.dot(vertex_normals, y_axis_world)
    nz = np.dot(vertex_normals, z_axis_world)
    rotated_vertex_normals = np.column_stack((nx, ny, nz))
    
    return {
        'points_2d': projected_points_2d,
        'points_3d': np.column_stack((x_proj, y_proj, z_cam)),
        'faces': sorted_faces,
        'face_dots': sorted_dots,
        'vertex_normals': rotated_vertex_normals,
        'z_values': z_cam  # 使用与透视投影相同的深度定义
    }
